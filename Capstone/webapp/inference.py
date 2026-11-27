"""
webapp/inference.py

Inference engine for the Oral Cancer Histopathology web application.

Wraps the verified Grad-CAM logic from src/gradcam_analysis.py so the
Flask app can call it without duplicating the gradient implementation.

Both model checkpoints are loaded ONCE at module import time and cached
in a module-level dict. The Flask app imports this module; never trains.
"""

import os
import sys
import io
import base64
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root on sys.path  (webapp/ lives one level below project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Protobuf guard (identical to every other module in this project)
_user_site = os.path.expanduser(r"~\AppData\Roaming\Python\Python310\site-packages")
_sys_site  = r"C:\Program Files\Python310\lib\site-packages"
if _user_site in sys.path and _sys_site in sys.path:
    import numpy as _np_preload   # noqa: F401
    sys.path.remove(_user_site)
    import google.protobuf         # noqa: F401
    sys.path.insert(1, _user_site)

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
from PIL import Image

from tensorflow.keras.applications.resnet50 import (
    preprocess_input as resnet50_preprocess_input,
)

# Reuse verified constants and functions from gradcam_analysis
from src.gradcam_analysis import (
    CLASS_NAMES,
    IMAGE_SIZE,
    THRESHOLD,
    CHECKPOINT,
    BACKBONE_NAME,
    GRADCAM_LAYER,
    DISPLAY,
    OVERLAY_ALPHA,
    build_gradcam_model,
    compute_gradcam,
    apply_colormap,
    create_overlay,
)

# ---------------------------------------------------------------------------
# GPU setup
# ---------------------------------------------------------------------------
def _configure_gpu():
    try:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            for g in gpus:
                tf.config.experimental.set_memory_growth(g, True)
            print(f"[GPU] {len(gpus)} GPU(s) – dynamic memory growth enabled.")
        else:
            print("[GPU] No GPU – running in CPU mode.")
    except Exception as exc:
        print(f"[GPU Warning] {exc}")

_configure_gpu()

# ---------------------------------------------------------------------------
# Module-level model cache: loaded once, reused across requests
# ---------------------------------------------------------------------------
_MODELS: dict = {}          # arch → tf.keras.Model
_GRADCAM: dict = {}         # arch → gradcam_info dict

def _load_all_models():
    """
    Loads both checkpoints at module import time.
    If a checkpoint is missing the error surfaces at startup, not per-request.
    No training, fine-tuning, or weight mutation occurs.
    """
    for arch in ("efficientnetb0", "resnet50"):
        ckpt = PROJECT_ROOT / CHECKPOINT[arch]
        if not ckpt.exists():
            raise FileNotFoundError(
                f"[Startup] Checkpoint not found: {ckpt}\n"
                f"Run src/train_{arch}.py first."
            )
        print(f"[Startup] Loading {DISPLAY[arch]} from {ckpt} …")
        model = tf.keras.models.load_model(str(ckpt))
        model.trainable = False
        _MODELS[arch] = model
        _GRADCAM[arch] = build_gradcam_model(model, arch)
        print(f"[Startup] {DISPLAY[arch]} ready. "
              f"Grad-CAM layer: '{GRADCAM_LAYER[arch]}'")

_load_all_models()

# ---------------------------------------------------------------------------
# Preprocessing  (mirrors gradcam_analysis.preprocess_image exactly)
# ---------------------------------------------------------------------------
def _preprocess_pil(pil_img: Image.Image, arch: str) -> tf.Tensor:
    """
    Accepts a PIL Image (any mode), converts to RGB, resizes to 224×224,
    applies architecture-correct preprocessing, returns (1,224,224,3) tensor.

    EfficientNetB0 : raw RGB float32 in [0, 255]
    ResNet50       : BGR zero-centred via resnet50_preprocess_input
    """
    img_rgb = pil_img.convert("RGB").resize(IMAGE_SIZE, Image.BILINEAR)
    arr = np.array(img_rgb, dtype=np.float32)                 # (224,224,3)
    tensor = tf.constant(arr)                                  # (224,224,3)

    if arch == "resnet50":
        tensor = resnet50_preprocess_input(tensor)             # BGR zero-centred

    return tf.expand_dims(tensor, axis=0)                      # (1,224,224,3)


# ---------------------------------------------------------------------------
# Heatmap → PNG base64 helpers
# ---------------------------------------------------------------------------
def _array_to_b64png(arr: np.ndarray) -> str:
    """Converts a uint8 HxWx3 numpy array to a base64-encoded PNG string."""
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


# ---------------------------------------------------------------------------
# Public API called by the Flask app
# ---------------------------------------------------------------------------
def predict_and_gradcam(pil_img: Image.Image, arch: str) -> dict:
    """
    Runs inference and Grad-CAM for one uploaded PIL image.

    Args:
        pil_img : PIL.Image.Image – the uploaded image (any size, any mode).
        arch    : 'efficientnetb0' or 'resnet50'.

    Returns a dict:
        {
            "arch"          : str,
            "display_name"  : str,
            "gradcam_layer" : str,
            "pred_class"    : str,   # 'Normal' or 'OSCC'
            "pred_label"    : int,   # 0 or 1
            "pred_score"    : float, # sigmoid output in [0,1]
            "confidence_pct": float, # 0–100
            "correct_class_score": float,  # score toward predicted class
            "original_b64"  : str,   # base64 PNG of display image
            "overlay_b64"   : str,   # base64 PNG of Grad-CAM overlay
            "heatmap_b64"   : str,   # base64 PNG of pure heatmap
            "heatmap_valid" : bool,
            "error"         : str or None,
        }
    """
    result = {
        "arch":           arch,
        "display_name":   DISPLAY[arch],
        "gradcam_layer":  GRADCAM_LAYER[arch],
        "pred_class":     None,
        "pred_label":     None,
        "pred_score":     None,
        "confidence_pct": None,
        "correct_class_score": None,
        "original_b64":   None,
        "overlay_b64":    None,
        "heatmap_b64":    None,
        "heatmap_valid":  False,
        "error":          None,
    }

    try:
        # --- Inference ---
        img_tensor = _preprocess_pil(pil_img, arch)
        model = _MODELS[arch]
        score_tensor = model(img_tensor, training=False)       # (1,1)
        score = float(score_tensor.numpy()[0, 0])

        pred_label = 1 if score >= THRESHOLD else 0
        pred_cls   = CLASS_NAMES[pred_label]

        # Confidence toward predicted class
        conf = score if pred_label == 1 else (1.0 - score)

        result["pred_class"]     = pred_cls
        result["pred_label"]     = pred_label
        result["pred_score"]     = round(score, 6)
        result["confidence_pct"] = round(conf * 100, 2)
        result["correct_class_score"] = round(conf, 6)

        # --- Display-quality original (uint8 RGB, 224×224) ---
        orig_arr = np.array(
            pil_img.convert("RGB").resize(IMAGE_SIZE, Image.BILINEAR),
            dtype=np.uint8
        )
        result["original_b64"] = _array_to_b64png(orig_arr)

        # --- Grad-CAM ---
        gradcam_info = _GRADCAM[arch]
        heatmap = compute_gradcam(gradcam_info, img_tensor)    # (224,224) float32

        heatmap_valid = (heatmap.shape == IMAGE_SIZE and heatmap.max() > 0.0)
        result["heatmap_valid"] = heatmap_valid

        heatmap_rgb = apply_colormap(heatmap)                  # (224,224,3) uint8
        overlay     = create_overlay(orig_arr, heatmap_rgb)    # (224,224,3) uint8

        result["heatmap_b64"] = _array_to_b64png(heatmap_rgb)
        result["overlay_b64"] = _array_to_b64png(overlay)

    except Exception as exc:
        result["error"] = str(exc)

    return result


def get_model_info() -> dict:
    """Returns static metadata about both loaded models for the UI."""
    return {
        arch: {
            "display_name":  DISPLAY[arch],
            "gradcam_layer": GRADCAM_LAYER[arch],
            "checkpoint":    CHECKPOINT[arch],
        }
        for arch in ("efficientnetb0", "resnet50")
    }
