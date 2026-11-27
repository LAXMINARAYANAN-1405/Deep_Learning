"""
src/gradcam_analysis.py

Grad-CAM visualisation for EfficientNetB0 and ResNet50 checkpoints.

Target convolutional layers (determined by inspecting saved checkpoints):
  - EfficientNetB0 : 'top_conv'          inside sub-model 'efficientnetb0'
                     → output (7, 7, 1280)
  - ResNet50       : 'conv5_block3_out'  inside sub-model 'resnet50'
                     → output (7, 7, 2048)

These are the final spatial feature maps before GlobalAveragePooling2D,
the canonical Grad-CAM target for each architecture.

Protocol:
  - Loads each best checkpoint independently (no training, no weight changes).
  - Preprocesses each image using the architecture-specific pipeline:
      EfficientNetB0 : raw RGB float32 in [0, 255]
      ResNet50       : BGR zero-centred via resnet50_preprocess_input
  - Only images from dataset/split/test are used.
  - For each selected image saves:
      <results/gradcam/<arch>/correct_normal/>    or
      <results/gradcam/<arch>/correct_oscc/>      or
      <results/gradcam/<arch>/misclassified/>
        {stem}_original.png
        {stem}_heatmap.png
        {stem}_overlay.png
  - Saves a summary CSV for each architecture under results/gradcam/<arch>/.
  - Verifies heatmap dimensions and non-zero activations.

Usage (small verification run; default N=4 images per category):
    cd <project_root>
    python src/gradcam_analysis.py --n-samples 4

Usage (full test-set pass):
    python src/gradcam_analysis.py --all
"""

import os
import sys
import csv
import time
import argparse
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root on sys.path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Protobuf guard (mirrors dataset_loader.py / models.py)
_user_site = os.path.expanduser(r"~\AppData\Roaming\Python\Python310\site-packages")
_sys_site  = r"C:\Program Files\Python310\lib\site-packages"
if _user_site in sys.path and _sys_site in sys.path:
    import numpy as _np_preload   # noqa: F401
    sys.path.remove(_user_site)
    import google.protobuf         # noqa: F401
    sys.path.insert(1, _user_site)

import tensorflow as tf
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image

from tensorflow.keras.applications.resnet50 import (
    preprocess_input as resnet50_preprocess_input,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLASS_NAMES   = ["Normal", "OSCC"]          # Normal = 0, OSCC = 1
IMAGE_SIZE    = (224, 224)
THRESHOLD     = 0.5

# Checkpoint paths (relative to project root)
CHECKPOINT = {
    "efficientnetb0": "models/efficientnetb0/efficientnetb0_best.keras",
    "resnet50":       "models/resnet50/resnet50_best.keras",
}

# Sub-model names inside the outer functional model
BACKBONE_NAME = {
    "efficientnetb0": "efficientnetb0",
    "resnet50":       "resnet50",
}

# Target Grad-CAM layer inside the backbone sub-model
# Confirmed by inspecting saved checkpoints (see _inspect_layers.py)
GRADCAM_LAYER = {
    "efficientnetb0": "top_conv",           # (7, 7, 1280) – last spatial conv
    "resnet50":       "conv5_block3_out",   # (7, 7, 2048) – last residual activation
}

# Output root directories
GRADCAM_ROOT = PROJECT_ROOT / "results" / "gradcam"
TEST_ROOT    = PROJECT_ROOT / "dataset" / "split" / "test"

DISPLAY = {
    "efficientnetb0": "EfficientNetB0",
    "resnet50":       "ResNet50",
}

# Sub-folder names for different prediction outcomes
SUBFOLDER = {
    "correct_normal": "correct_normal",
    "correct_oscc":   "correct_oscc",
    "misclassified":  "misclassified",
}

# Overlay alpha: 0 = only image, 1 = only heatmap; 0.45 gives clear anatomy + heatmap
OVERLAY_ALPHA = 0.45


# ---------------------------------------------------------------------------
# GPU configuration
# ---------------------------------------------------------------------------
def configure_gpu():
    try:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            for g in gpus:
                tf.config.experimental.set_memory_growth(g, True)
            print(f"[GPU] {len(gpus)} GPU(s) – dynamic memory growth enabled.")
        else:
            print("[GPU] No GPU detected – CPU mode.")
    except Exception as exc:
        print(f"[GPU Warning] {exc}")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_checkpoint(arch: str) -> tf.keras.Model:
    """
    Loads the saved best checkpoint for the given architecture.
    Sets model.trainable = False to guarantee no weight mutation.
    """
    ckpt = PROJECT_ROOT / CHECKPOINT[arch]
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt}\n"
            f"Train {arch} first (src/train_{arch}.py)."
        )
    print(f"[Load] {DISPLAY[arch]} ← {ckpt}")
    model = tf.keras.models.load_model(str(ckpt))
    model.trainable = False
    return model


# ---------------------------------------------------------------------------
# Architecture-specific preprocessing
# ---------------------------------------------------------------------------
def preprocess_image(img_path: Path, arch: str) -> tf.Tensor:
    """
    Loads a JPEG/PNG from disk, resizes to 224×224, and applies the
    architecture-correct preprocessing:
        EfficientNetB0 : raw RGB float32 in [0, 255]
        ResNet50       : BGR zero-centred (resnet50_preprocess_input)

    Returns a tensor of shape (1, 224, 224, 3) ready for model inference.
    """
    raw = tf.io.read_file(str(img_path))
    img = tf.image.decode_jpeg(raw, channels=3)
    img = tf.image.resize(img, IMAGE_SIZE, method="bilinear")   # (224, 224, 3)
    img = tf.cast(img, tf.float32)

    if arch == "resnet50":
        img = resnet50_preprocess_input(img)                     # BGR zero-centred
    # EfficientNetB0: keep raw [0, 255] – internal Rescaling layer handles it

    return tf.expand_dims(img, axis=0)                           # (1, 224, 224, 3)


def load_display_image(img_path: Path) -> np.ndarray:
    """
    Loads an image as uint8 RGB numpy array for display / saving purposes.
    Independent of preprocessing; never used for inference.
    """
    pil_img = Image.open(img_path).convert("RGB").resize(IMAGE_SIZE)
    return np.array(pil_img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Grad-CAM engine
# ---------------------------------------------------------------------------
def build_gradcam_model(model: tf.keras.Model, arch: str) -> dict:
    """
    Returns a dict of references needed to run GradientTape-based Grad-CAM,
    without constructing a new tf.keras.Model (which would fail because the
    backbone sub-model has its own disconnected InputLayer).

    Strategy:
      We will call model(input, training=False) inside GradientTape and
      intercept the target layer's output by registering a forward hook via
      a tf.Variable + a custom tf.keras.callbacks approach — but Keras 2.x
      doesn't have PyTorch-style hooks.

    Actual strategy used here (compatible with Keras 2.10 / TF 2.10):
      Build a small *backbone-only* auxiliary model using backbone.input →
      target_layer.output + backbone.output, then chain the outer head layers
      manually in compute_gradcam.

    Returns a plain dict:
      {
        "backbone"       : the backbone sub-model Functional model,
        "backbone_model" : auxiliary Model(backbone.input → [conv_out, backbone_out]),
        "head_layers"    : list of outer head layers to apply after the backbone,
        "arch"           : arch string,
      }
    """
    backbone_name     = BACKBONE_NAME[arch]
    target_layer_name = GRADCAM_LAYER[arch]

    backbone     = model.get_layer(backbone_name)
    target_layer = backbone.get_layer(target_layer_name)

    # Build a 2-output model entirely WITHIN the backbone's own graph.
    # backbone.input  and target_layer.output are both rooted at backbone's
    # own InputLayer — so this is always a connected sub-graph.
    backbone_grad_model = tf.keras.Model(
        inputs  = backbone.input,
        outputs = [target_layer.output, backbone.output],
        name    = f"backbone_gradcam_{arch}"
    )

    # Collect the outer head layers in forward order (skip Input + backbone)
    head_layers = []
    for lyr in model.layers:
        if isinstance(lyr, tf.keras.layers.InputLayer):
            continue
        if lyr.name == backbone_name:
            continue
        head_layers.append(lyr)

    return {
        "backbone_grad_model": backbone_grad_model,
        "head_layers":         head_layers,
        "arch":                arch,
    }


def compute_gradcam(
    gradcam_info: dict,
    img_tensor: tf.Tensor,
) -> np.ndarray:
    """
    Computes the Grad-CAM heatmap using GradientTape.

    Uses backbone_grad_model (backbone.input → [conv_out, backbone_out])
    and applies outer head layers manually to get the final prediction.

    Algorithm:
      1. Forward pass: backbone produces conv_features and backbone_output.
      2. Head layers (GAP → Dense → Dropout → Dense) applied to backbone_output.
      3. GradientTape records gradients of the sigmoid score w.r.t. conv_features.
      4. Global-average-pool grads → channel importance weights α_k.
      5. Weighted sum Σ α_k · A_k → (H, W) heatmap.
      6. ReLU + normalise to [0, 1] + bilinear upsample to 224×224.

    Args:
        gradcam_info : dict returned by build_gradcam_model().
        img_tensor   : Preprocessed (1, 224, 224, 3) float32 tensor.

    Returns:
        heatmap: float32 numpy array of shape (224, 224), values in [0, 1].
    """
    backbone_grad_model = gradcam_info["backbone_grad_model"]
    head_layers         = gradcam_info["head_layers"]

    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        conv_outputs, backbone_out = backbone_grad_model(img_tensor, training=False)
        # Apply outer head layers to get final sigmoid prediction
        x = backbone_out
        for lyr in head_layers:
            x = lyr(x, training=False)
        class_score = x[:, 0]   # shape (1,)

    # Gradient of score w.r.t. final conv feature map
    grads = tape.gradient(class_score, conv_outputs)   # (1, H, W, C)

    if grads is None:
        raise RuntimeError(
            "GradientTape returned None gradients. "
            "Ensure the target layer is reachable from the model input."
        )

    # Global-average-pool gradients → importance weight per channel  (C,)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Spatial feature maps (drop batch dim)  → (H, W, C)
    conv_map = conv_outputs[0]

    # Weighted combination: α_k · A_k  summed over channels  → (H, W)
    heatmap = tf.einsum("hwc,c->hw", conv_map, pooled_grads)

    # ReLU: keep only positive influences
    heatmap = tf.nn.relu(heatmap)

    heatmap_np = heatmap.numpy()
    h_max = heatmap_np.max()

    if h_max == 0.0:
        # All-zero: very low-confidence prediction; return zero map
        return heatmap_np.astype(np.float32)

    heatmap_np = heatmap_np / h_max

    # Bilinear upsample (H, W) → (224, 224)
    heatmap_resized = tf.image.resize(
        heatmap_np[:, :, np.newaxis],
        IMAGE_SIZE,
        method="bilinear"
    ).numpy()[:, :, 0]

    return heatmap_resized.astype(np.float32)


def apply_colormap(heatmap: np.ndarray, cmap_name: str = "jet") -> np.ndarray:
    """
    Maps a normalised [0,1] heatmap to an RGB uint8 image using the given colormap.

    Args:
        heatmap   : float32 array (224, 224) in [0, 1].
        cmap_name : Matplotlib colormap name (consistent for both models).

    Returns:
        RGB uint8 array (224, 224, 3).
    """
    cmap = cm.get_cmap(cmap_name)
    rgba = cmap(heatmap)                              # (224, 224, 4) float64 in [0,1]
    rgb  = (rgba[:, :, :3] * 255).astype(np.uint8)   # drop alpha, scale to uint8
    return rgb


def create_overlay(
    orig_img: np.ndarray,
    heatmap_rgb: np.ndarray,
    alpha: float = OVERLAY_ALPHA,
) -> np.ndarray:
    """
    Alpha-blends the Grad-CAM colour heatmap onto the original image.

    overlay = (1 - alpha) * orig + alpha * heatmap

    Args:
        orig_img    : uint8 RGB array (224, 224, 3).
        heatmap_rgb : uint8 RGB array (224, 224, 3) from apply_colormap().
        alpha       : weight for the heatmap (default 0.45).

    Returns:
        uint8 RGB array (224, 224, 3).
    """
    orig_f    = orig_img.astype(np.float32)
    heatmap_f = heatmap_rgb.astype(np.float32)
    blended   = (1.0 - alpha) * orig_f + alpha * heatmap_f
    return np.clip(blended, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Output saving utilities
# ---------------------------------------------------------------------------
def save_triplet(
    out_dir: Path,
    stem: str,
    orig_img: np.ndarray,
    heatmap: np.ndarray,
    overlay: np.ndarray,
    true_cls: str,
    pred_cls: str,
    score: float,
    correct: bool,
    arch: str,
    dpi: int = 150,
):
    """
    Saves three PNG files for one image:
      {stem}_original.png  — original test image (uint8 RGB)
      {stem}_heatmap.png   — colourised Grad-CAM heatmap
      {stem}_overlay.png   — Grad-CAM blended onto the original

    Also generates a combined 1×3 figure for quick visual inspection.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Individual saves (PIL) ---
    Image.fromarray(orig_img).save(out_dir / f"{stem}_original.png")
    Image.fromarray(apply_colormap(heatmap)).save(out_dir / f"{stem}_heatmap.png")
    Image.fromarray(overlay).save(out_dir / f"{stem}_overlay.png")

    # --- Combined 1×3 figure ---
    correctness = "Correct" if correct else "WRONG"
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    fig.suptitle(
        f"{DISPLAY[arch]}  |  True: {true_cls}  Pred: {pred_cls}  "
        f"Score: {score:.4f}  [{correctness}]\n"
        f"Grad-CAM layer: {GRADCAM_LAYER[arch]}",
        fontsize=10, fontweight="bold"
    )

    for ax, img_arr, title in zip(
        axes,
        [orig_img, apply_colormap(heatmap), overlay],
        ["Original", "Grad-CAM Heatmap", "Overlay"]
    ):
        ax.imshow(img_arr)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}_combined.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Heatmap validation
# ---------------------------------------------------------------------------
def validate_heatmap(heatmap: np.ndarray, stem: str) -> bool:
    """
    Checks that the heatmap:
      1. Has the expected spatial dimensions (224×224).
      2. Contains at least one non-zero value.

    Returns True if valid, False if degenerate (logs warning).
    """
    if heatmap.shape != IMAGE_SIZE:
        print(f"  [WARN] {stem}: unexpected heatmap shape {heatmap.shape}")
        return False
    if heatmap.max() == 0.0:
        print(f"  [WARN] {stem}: heatmap is all-zero (zero-activation). "
              "Prediction confidence may be near 0.5.")
        return False
    return True


# ---------------------------------------------------------------------------
# CSV logging
# ---------------------------------------------------------------------------
CSV_FIELDNAMES = [
    "filename", "arch", "gradcam_layer",
    "true_class", "pred_class", "pred_score",
    "correct", "category", "heatmap_valid",
    "heatmap_max", "heatmap_min",
    "orig_path", "heatmap_path", "overlay_path",
]


def init_csv(csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()


def append_csv_row(csv_path: Path, row: dict):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Image selection logic
# ---------------------------------------------------------------------------
def select_images(
    test_root: Path,
    n_samples: int,
    process_all: bool,
) -> list:
    """
    Returns a list of (img_path, true_label_int) tuples sampled from the
    test directory.  Normal=0, OSCC=1.

    When process_all=True returns every image in both classes.
    When process_all=False returns up to n_samples from each class,
    alternating so the small verification run spans both classes.
    """
    normal_imgs = sorted((test_root / "Normal").glob("*.jpg")) + \
                  sorted((test_root / "Normal").glob("*.png"))
    oscc_imgs   = sorted((test_root / "OSCC").glob("*.jpg")) + \
                  sorted((test_root / "OSCC").glob("*.png"))

    if process_all:
        candidates = (
            [(p, 0) for p in normal_imgs] +
            [(p, 1) for p in oscc_imgs]
        )
    else:
        # Take up to n_samples from each class
        candidates = (
            [(p, 0) for p in normal_imgs[:n_samples]] +
            [(p, 1) for p in oscc_imgs[:n_samples]]
        )

    return candidates


# ---------------------------------------------------------------------------
# Per-architecture evaluation loop
# ---------------------------------------------------------------------------
def run_gradcam_for_arch(
    arch: str,
    candidates: list,
    n_examples: int,
) -> list:
    """
    Runs the full Grad-CAM pipeline for one architecture.

    Args:
        arch        : 'efficientnetb0' or 'resnet50'.
        candidates  : list of (img_path, true_label_int).
        n_examples  : max images per outcome category to save
                      (correct_normal, correct_oscc, misclassified).
                      Set to a large number to process all.

    Returns:
        list of result dicts (one per image processed).
    """
    # ---- Load model and build Grad-CAM auxiliary model ----
    model        = load_checkpoint(arch)
    gradcam_info = build_gradcam_model(model, arch)

    arch_out_root = GRADCAM_ROOT / arch
    csv_path      = arch_out_root / "gradcam_results.csv"
    init_csv(csv_path)

    # Category counters for capping per-outcome saves
    counters = {"correct_normal": 0, "correct_oscc": 0, "misclassified": 0}
    results  = []

    print(f"\n[GradCAM] Processing {len(candidates)} images for {DISPLAY[arch]} …")
    t_arch = time.time()

    for img_path, true_label in candidates:
        stem      = img_path.stem
        true_cls  = CLASS_NAMES[true_label]

        # 1. Preprocess for inference
        img_tensor = preprocess_image(img_path, arch)

        # 2. Predict
        score_tensor = model(img_tensor, training=False)   # (1, 1)
        score        = float(score_tensor.numpy()[0, 0])
        pred_label   = 1 if score >= THRESHOLD else 0
        pred_cls     = CLASS_NAMES[pred_label]
        correct      = (pred_label == true_label)

        # 3. Categorise
        if correct and true_label == 0:
            category = "correct_normal"
        elif correct and true_label == 1:
            category = "correct_oscc"
        else:
            category = "misclassified"

        # 4. Determine output sub-directory
        out_dir = arch_out_root / SUBFOLDER[category]

        # 5. Compute Grad-CAM
        heatmap = compute_gradcam(gradcam_info, img_tensor)

        # 6. Validate heatmap
        valid = validate_heatmap(heatmap, stem)
        h_max = float(heatmap.max())
        h_min = float(heatmap.min())

        # 7. Load display-quality original image (uint8 RGB, no preprocessing)
        orig_img    = load_display_image(img_path)
        heatmap_rgb = apply_colormap(heatmap)
        overlay     = create_overlay(orig_img, heatmap_rgb)

        # 8. Save (honour per-category cap)
        saved = False
        if counters[category] < n_examples:
            save_triplet(
                out_dir  = out_dir,
                stem     = stem,
                orig_img = orig_img,
                heatmap  = heatmap,
                overlay  = overlay,
                true_cls = true_cls,
                pred_cls = pred_cls,
                score    = score,
                correct  = correct,
                arch     = arch,
            )
            counters[category] += 1
            saved = True

        # 9. Build relative paths for CSV (or empty strings if not saved)
        rel = lambda p: str(p.relative_to(PROJECT_ROOT)) if saved else ""
        orig_p    = rel(out_dir / f"{stem}_original.png")
        hmap_p    = rel(out_dir / f"{stem}_heatmap.png")
        overlay_p = rel(out_dir / f"{stem}_overlay.png")

        row = {
            "filename":     img_path.name,
            "arch":         DISPLAY[arch],
            "gradcam_layer": GRADCAM_LAYER[arch],
            "true_class":   true_cls,
            "pred_class":   pred_cls,
            "pred_score":   round(score, 6),
            "correct":      correct,
            "category":     category,
            "heatmap_valid": valid,
            "heatmap_max":  round(h_max, 6),
            "heatmap_min":  round(h_min, 6),
            "orig_path":    orig_p,
            "heatmap_path": hmap_p,
            "overlay_path": overlay_p,
        }
        append_csv_row(csv_path, row)
        results.append(row)

        status = "✓" if correct else "✗"
        saved_flag = " [saved]" if saved else ""
        print(f"  {status} {img_path.name:40s}  "
              f"true={true_cls:6s}  pred={pred_cls:6s}  "
              f"score={score:.4f}  "
              f"hmap_max={h_max:.4f}{saved_flag}")

    elapsed = time.time() - t_arch
    print(f"\n[GradCAM] {DISPLAY[arch]} done in {elapsed:.1f}s")
    print(f"          Saved → {arch_out_root}")
    print(f"          CSV   → {csv_path}")
    print(f"          Category counts: {counters}")

    return results


# ---------------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------------
def print_arch_summary(arch: str, results: list):
    total   = len(results)
    correct = sum(1 for r in results if r["correct"])
    invalid = sum(1 for r in results if not r["heatmap_valid"])
    print(f"\n  {DISPLAY[arch]:20s}  "
          f"total={total:4d}  "
          f"correct={correct:4d} ({100*correct/max(total,1):.1f}%)  "
          f"zero-heatmaps={invalid}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(
    n_samples:   int  = 4,
    process_all: bool = False,
    n_examples:  int  = None,
):
    """
    Main entry-point.

    Args:
        n_samples   : Images per class to run through Grad-CAM (ignored if process_all).
        process_all : If True, process every image in the test set.
        n_examples  : Max saved images per outcome category per model.
                      Defaults to n_samples when not process_all, else unbounded.
    """
    configure_gpu()

    if not TEST_ROOT.exists():
        raise FileNotFoundError(
            f"Test directory not found: {TEST_ROOT}\n"
            "Run src/split_dataset.py first."
        )

    if n_examples is None:
        n_examples = n_samples if not process_all else 10_000

    print("\n" + "=" * 72)
    print("ORAL CANCER — GRAD-CAM ANALYSIS")
    print("=" * 72)
    print(f"  Test directory      : {TEST_ROOT}")
    print(f"  Mode                : {'FULL TEST SET' if process_all else f'VERIFICATION ({n_samples} per class)'}")
    print(f"  Max saved/category  : {n_examples}")
    print(f"  EfficientNetB0 layer: {GRADCAM_LAYER['efficientnetb0']}")
    print(f"  ResNet50 layer      : {GRADCAM_LAYER['resnet50']}")
    print(f"  Overlay alpha       : {OVERLAY_ALPHA}")
    print(f"  Decision threshold  : {THRESHOLD}")
    print("=" * 72)

    candidates = select_images(TEST_ROOT, n_samples, process_all)
    print(f"\n  Selected {len(candidates)} images "
          f"({sum(1 for _,l in candidates if l==0)} Normal, "
          f"{sum(1 for _,l in candidates if l==1)} OSCC)")

    all_results = {}
    for arch in ["efficientnetb0", "resnet50"]:
        all_results[arch] = run_gradcam_for_arch(arch, candidates, n_examples)

    # ----- Final summary -----
    print("\n" + "=" * 72)
    print("GRAD-CAM SUMMARY")
    print("=" * 72)
    for arch in ["efficientnetb0", "resnet50"]:
        print_arch_summary(arch, all_results[arch])

    print("\n  Output locations:")
    for arch in ["efficientnetb0", "resnet50"]:
        arch_dir = GRADCAM_ROOT / arch
        print(f"    {DISPLAY[arch]:20s} → {arch_dir}")
        for sub in SUBFOLDER.values():
            d = arch_dir / sub
            n = len(list(d.glob("*_combined.png"))) if d.exists() else 0
            print(f"       {sub:20s}: {n} combined figures")

    print("\n  Selected Grad-CAM layers (confirmed from checkpoint inspection):")
    print(f"    EfficientNetB0 : '{GRADCAM_LAYER['efficientnetb0']}'  "
          f"(shape 7×7×1280, final spatial conv before GAP)")
    print(f"    ResNet50       : '{GRADCAM_LAYER['resnet50']}'  "
          f"(shape 7×7×2048, last residual block activation)")
    print("=" * 72)

    return all_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Grad-CAM visualisation for EfficientNetB0 and ResNet50."
    )
    p.add_argument(
        "--n-samples", type=int, default=4,
        help="Images per class for the verification run (default: 4)."
    )
    p.add_argument(
        "--n-examples", type=int, default=None,
        help="Max saved images per outcome category per model "
             "(default: same as --n-samples for verification, unlimited for --all)."
    )
    p.add_argument(
        "--all", dest="process_all", action="store_true",
        help="Process every image in the test set."
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        n_samples   = args.n_samples,
        process_all = args.process_all,
        n_examples  = args.n_examples,
    )
