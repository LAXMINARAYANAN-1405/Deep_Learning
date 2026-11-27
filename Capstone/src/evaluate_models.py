"""
src/evaluate_models.py

Post-training evaluation of EfficientNetB0 and ResNet50 checkpoints on the
untouched test partition (dataset/split/test).

Evaluation protocol:
  - Loads each model's best saved checkpoint independently (no retraining).
  - Uses src/dataset_loader.get_dataset() with the correct per-architecture
    preprocessing (EfficientNetB0: raw [0,255] RGB; ResNet50: BGR zero-centred).
  - Test dataset is never shuffled; no train/val data are touched.
  - Class mapping:  Normal = 0  |  OSCC = 1  (defined in dataset_loader.CLASS_NAMES).

Metrics computed per model (threshold = 0.5):
  Accuracy, Precision (OSCC), Recall/Sensitivity (OSCC), Specificity (Normal Recall),
  F1-score, ROC-AUC, PR-AUC, Confusion Matrix.

Plots saved under  results/comparison/:
  - Confusion matrices (individual & side-by-side).
  - ROC curves (individual & overlaid comparison).
  - Precision-Recall curves (individual & overlaid comparison).

Tabular output saved under results/:
  - results/efficientnetb0/test_metrics.json
  - results/resnet50/test_metrics.json
  - results/comparison/test_metrics_comparison.csv
  - results/comparison/test_metrics_comparison.json

Usage:
  cd <project_root>
  python src/evaluate_models.py [--batch-size 16] [--threshold 0.5]
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root on sys.path so relative imports of src.* work correctly
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Suppress TF informational logs (must precede TF import)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# ---------------------------------------------------------------------------
# Protobuf version-conflict guard (mirrors dataset_loader.py / models.py)
# Ensures numpy 1.26.4 loads from user-site and protobuf 3.19.6 from system-site.
# ---------------------------------------------------------------------------
_user_site = os.path.expanduser(r"~\AppData\Roaming\Python\Python310\site-packages")
_sys_site  = r"C:\Program Files\Python310\lib\site-packages"

if _user_site in sys.path and _sys_site in sys.path:
    import numpy as _np_preload   # noqa: F401 – loads numpy 1.26.4 from user-site first
    sys.path.remove(_user_site)
    import google.protobuf         # noqa: F401 – loads protobuf 3.19.6 from system-site
    sys.path.insert(1, _user_site)

# ---------------------------------------------------------------------------
# TF / Keras imports
# ---------------------------------------------------------------------------
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend – safe for headless runs
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

# Project-specific imports (preprocessing pipeline)
from src.dataset_loader import get_dataset, CLASS_NAMES, DEFAULT_BATCH_SIZE

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# CLASS_NAMES = ['Normal', 'OSCC']  →  Normal = 0, OSCC = 1
NORMAL_IDX = 0   # index of 'Normal' in CLASS_NAMES
OSCC_IDX   = 1   # index of 'OSCC'   in CLASS_NAMES

CHECKPOINT_MAP = {
    "efficientnetb0": "models/efficientnetb0/efficientnetb0_best.keras",
    "resnet50":       "models/resnet50/resnet50_best.keras",
}

RESULTS_MAP = {
    "efficientnetb0": "results/efficientnetb0",
    "resnet50":       "results/resnet50",
}

COMPARISON_DIR = "results/comparison"
TEST_DIR       = "dataset/split/test"

DISPLAY_NAMES = {
    "efficientnetb0": "EfficientNetB0",
    "resnet50":       "ResNet50",
}

COLORS = {
    "efficientnetb0": "#1f77b4",   # blue
    "resnet50":       "#d62728",   # red
}


# ---------------------------------------------------------------------------
# GPU memory configuration
# ---------------------------------------------------------------------------
def configure_gpu_memory():
    """Enable dynamic GPU memory growth to avoid OOM on RTX 2050 (4 GB)."""
    try:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"[GPU] {len(gpus)} GPU(s) detected – dynamic memory growth enabled.")
        else:
            print("[GPU] No physical GPU detected – running in CPU mode.")
    except Exception as exc:
        print(f"[GPU Warning] {exc}")


# ---------------------------------------------------------------------------
# Helper: load model from checkpoint
# ---------------------------------------------------------------------------
def load_checkpoint(model_key: str, project_root: Path) -> tf.keras.Model:
    """
    Loads a saved Keras checkpoint without rebuilding or retraining it.

    Args:
        model_key: 'efficientnetb0' or 'resnet50'.
        project_root: Absolute path to the project root directory.

    Returns:
        Loaded tf.keras.Model in inference-only mode.
    """
    ckpt_rel = CHECKPOINT_MAP[model_key]
    ckpt_path = project_root / ckpt_rel

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Please train the {model_key} model first (src/train_{model_key}.py)."
        )

    print(f"\n[Load] Loading {DISPLAY_NAMES[model_key]} from: {ckpt_path}")
    model = tf.keras.models.load_model(str(ckpt_path))
    model.trainable = False          # Strictly inference-only
    print(f"[Load] {DISPLAY_NAMES[model_key]} loaded successfully.")
    return model


# ---------------------------------------------------------------------------
# Helper: collect ground-truth labels and raw predictions from test dataset
# ---------------------------------------------------------------------------
def collect_predictions(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    model_key: str,
) -> tuple:
    """
    Runs a forward pass over every batch in test_ds and gathers:
      - y_true  : integer ground-truth labels (0=Normal, 1=OSCC)
      - y_proba : raw sigmoid probabilities for OSCC (class 1)

    No shuffling occurs here; test_ds is already deterministic.

    Returns:
        (y_true: np.ndarray, y_proba: np.ndarray)
    """
    all_labels = []
    all_proba  = []

    print(f"[Inference] Running {DISPLAY_NAMES[model_key]} on test set …", flush=True)
    t0 = time.time()

    for batch_images, batch_labels in test_ds:
        preds = model(batch_images, training=False)       # shape (B, 1)
        all_proba.append(preds.numpy().flatten())
        all_labels.append(batch_labels.numpy().flatten().astype(int))

    elapsed = time.time() - t0
    y_true  = np.concatenate(all_labels)
    y_proba = np.concatenate(all_proba)

    n_total  = len(y_true)
    n_normal = int((y_true == NORMAL_IDX).sum())
    n_oscc   = int((y_true == OSCC_IDX).sum())

    print(f"[Inference] Done in {elapsed:.1f}s  |  "
          f"Total: {n_total}  Normal: {n_normal}  OSCC: {n_oscc}")
    return y_true, y_proba, elapsed


# ---------------------------------------------------------------------------
# Helper: compute all evaluation metrics from labels + probabilities
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> dict:
    """
    Computes the full metric suite for a binary classifier.

    Decision boundary is applied at `threshold` (default 0.5) to convert
    continuous sigmoid probabilities into hard predictions.

    Metric definitions (positive class = OSCC = 1):
        Sensitivity / Recall   : TP / (TP + FN)      – OSCC correctly identified
        Specificity            : TN / (TN + FP)      – Normal correctly identified
        Precision (PPV)        : TP / (TP + FP)
        F1-Score               : 2 * P * R / (P + R)
        ROC-AUC                : area under ROC curve (threshold-free)
        PR-AUC                 : area under Precision-Recall curve (threshold-free)

    Args:
        y_true  : integer labels (0 = Normal, 1 = OSCC).
        y_proba : sigmoid output probabilities in [0, 1].
        threshold: decision boundary (default 0.5).

    Returns:
        dict of named metric values.
    """
    y_pred = (y_proba >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[NORMAL_IDX, OSCC_IDX])
    # cm layout:
    #   [[TN  FP]
    #    [FN  TP]]
    TN, FP, FN, TP = cm.ravel()

    accuracy    = (TP + TN) / (TP + TN + FP + FN)
    precision   = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0.0   # Recall / OSCC recall
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0   # Normal recall
    f1          = (2 * precision * sensitivity / (precision + sensitivity)
                   if (precision + sensitivity) > 0 else 0.0)

    # Threshold-free curve metrics
    fpr, tpr, _ = roc_curve(y_true, y_proba, pos_label=OSCC_IDX)
    roc_auc_val  = auc(fpr, tpr)
    pr_auc_val   = average_precision_score(y_true, y_proba, pos_label=OSCC_IDX)

    return {
        "threshold": float(threshold),
        "accuracy":    round(float(accuracy),    6),
        "precision":   round(float(precision),   6),
        "sensitivity": round(float(sensitivity), 6),   # = recall (OSCC)
        "specificity": round(float(specificity), 6),   # = recall (Normal)
        "f1_score":    round(float(f1),          6),
        "roc_auc":     round(float(roc_auc_val), 6),
        "pr_auc":      round(float(pr_auc_val),  6),
        "confusion_matrix": {
            "TN": int(TN), "FP": int(FP),
            "FN": int(FN), "TP": int(TP),
        },
        "support": {
            "total":  int(len(y_true)),
            "normal": int((y_true == NORMAL_IDX).sum()),
            "oscc":   int((y_true == OSCC_IDX).sum()),
        },
        # Store curves for downstream plotting
        "_roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "_prc": {
            "precision": None,  # filled below
            "recall":    None,
        },
    }


def _attach_prc(metrics_dict: dict, y_true: np.ndarray, y_proba: np.ndarray):
    """Computes and attaches precision-recall curve arrays in-place."""
    prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_proba, pos_label=OSCC_IDX)
    metrics_dict["_prc"]["precision"] = prec_arr.tolist()
    metrics_dict["_prc"]["recall"]    = rec_arr.tolist()


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def _save_fig(fig, path: Path, dpi: int = 200):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved → {path}")


def plot_confusion_matrix(cm_dict: dict, model_key: str, out_dir: Path):
    """
    Saves a colour-annotated confusion matrix for a single model.

    Layout (rows = true labels, cols = predicted labels):
        [[ TN   FP ]
         [ FN   TP ]]
    """
    TN = cm_dict["TN"]; FP = cm_dict["FP"]
    FN = cm_dict["FN"]; TP = cm_dict["TP"]
    matrix = np.array([[TN, FP], [FN, TP]])
    labels = CLASS_NAMES   # ['Normal', 'OSCC']

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(
        f"{DISPLAY_NAMES[model_key]}: Confusion Matrix\n"
        f"(Normal=0 · OSCC=1)",
        fontsize=12, fontweight="bold"
    )

    # Annotate cells
    thresh = matrix.max() / 2.0
    for r in range(2):
        for c in range(2):
            ax.text(
                c, r, f"{matrix[r, c]}",
                ha="center", va="center", fontsize=14,
                color="white" if matrix[r, c] > thresh else "black"
            )

    fig.tight_layout()
    _save_fig(fig, out_dir / f"confusion_matrix_{model_key}.png")


def plot_confusion_matrices_side_by_side(results: dict, out_dir: Path):
    """Saves both confusion matrices side-by-side for easy comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    labels = CLASS_NAMES

    for ax, model_key in zip(axes, ["efficientnetb0", "resnet50"]):
        cm_d = results[model_key]["metrics"]["confusion_matrix"]
        matrix = np.array([[cm_d["TN"], cm_d["FP"]], [cm_d["FN"], cm_d["TP"]]])
        im = ax.imshow(matrix, cmap="Blues", aspect="auto")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_yticklabels(labels, fontsize=10)
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("True", fontsize=10)
        ax.set_title(
            f"{DISPLAY_NAMES[model_key]}\n"
            f"Acc={results[model_key]['metrics']['accuracy']:.4f}",
            fontsize=11, fontweight="bold"
        )
        thresh = matrix.max() / 2.0
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{matrix[r, c]}",
                        ha="center", va="center", fontsize=12,
                        color="white" if matrix[r, c] > thresh else "black")

    fig.suptitle(
        "Confusion Matrices — Test Set (Normal=0 · OSCC=1)",
        fontsize=13, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    _save_fig(fig, out_dir / "confusion_matrices_comparison.png")


def plot_roc_curves(results: dict, out_dir: Path):
    """Saves individual ROC curve per model, then an overlaid comparison."""
    for model_key in ["efficientnetb0", "resnet50"]:
        m   = results[model_key]["metrics"]
        fpr = np.array(m["_roc"]["fpr"])
        tpr = np.array(m["_roc"]["tpr"])

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, lw=2, color=COLORS[model_key],
                label=f"AUC = {m['roc_auc']:.4f}")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
        ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=12)
        ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
        ax.set_title(
            f"{DISPLAY_NAMES[model_key]}: ROC Curve (Test Set)",
            fontsize=12, fontweight="bold"
        )
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()
        _save_fig(fig, out_dir / f"roc_curve_{model_key}.png")

    # Overlaid comparison
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for model_key in ["efficientnetb0", "resnet50"]:
        m   = results[model_key]["metrics"]
        fpr = np.array(m["_roc"]["fpr"])
        tpr = np.array(m["_roc"]["tpr"])
        ax.plot(fpr, tpr, lw=2.2, color=COLORS[model_key],
                label=f"{DISPLAY_NAMES[model_key]}  AUC = {m['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
    ax.set_title("ROC Curves Comparison — Test Set", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    _save_fig(fig, out_dir / "roc_curves_comparison.png")


def plot_pr_curves(results: dict, out_dir: Path):
    """Saves individual Precision-Recall curve per model, then overlaid."""
    for model_key in ["efficientnetb0", "resnet50"]:
        m    = results[model_key]["metrics"]
        prec = np.array(m["_prc"]["precision"])
        rec  = np.array(m["_prc"]["recall"])

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(rec, prec, lw=2, color=COLORS[model_key],
                label=f"PR-AUC = {m['pr_auc']:.4f}")
        # Baseline: random classifier (proportion of positives)
        baseline = results[model_key]["metrics"]["support"]["oscc"] / \
                   results[model_key]["metrics"]["support"]["total"]
        ax.axhline(baseline, color="gray", linestyle="--", lw=1,
                   label=f"Baseline (OSCC prevalence = {baseline:.2f})")
        ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("Recall (Sensitivity)", fontsize=12)
        ax.set_ylabel("Precision (PPV)", fontsize=12)
        ax.set_title(
            f"{DISPLAY_NAMES[model_key]}: Precision-Recall Curve (Test Set)",
            fontsize=12, fontweight="bold"
        )
        ax.legend(loc="upper right", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()
        _save_fig(fig, out_dir / f"pr_curve_{model_key}.png")

    # Overlaid comparison
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for model_key in ["efficientnetb0", "resnet50"]:
        m    = results[model_key]["metrics"]
        prec = np.array(m["_prc"]["precision"])
        rec  = np.array(m["_prc"]["recall"])
        ax.plot(rec, prec, lw=2.2, color=COLORS[model_key],
                label=f"{DISPLAY_NAMES[model_key]}  PR-AUC = {m['pr_auc']:.4f}")
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall (Sensitivity)", fontsize=12)
    ax.set_ylabel("Precision (PPV)", fontsize=12)
    ax.set_title("Precision-Recall Curves Comparison — Test Set",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    _save_fig(fig, out_dir / "pr_curves_comparison.png")


def plot_metrics_bar_chart(results: dict, out_dir: Path):
    """
    Generates a grouped bar chart comparing key scalar metrics side-by-side.
    """
    metric_keys = ["accuracy", "precision", "sensitivity", "specificity",
                   "f1_score", "roc_auc", "pr_auc"]
    metric_labels = ["Accuracy", "Precision", "Sensitivity\n(Recall/OSCC)",
                     "Specificity\n(Recall/Normal)", "F1-Score", "ROC-AUC", "PR-AUC"]

    eff_vals = [results["efficientnetb0"]["metrics"][k] for k in metric_keys]
    res_vals = [results["resnet50"]["metrics"][k]       for k in metric_keys]

    x  = np.arange(len(metric_keys))
    w  = 0.35

    fig, ax = plt.subplots(figsize=(12, 5.5))
    bars_eff = ax.bar(x - w/2, eff_vals, width=w,
                      color=COLORS["efficientnetb0"], label=DISPLAY_NAMES["efficientnetb0"],
                      edgecolor="white", linewidth=0.5)
    bars_res = ax.bar(x + w/2, res_vals, width=w,
                      color=COLORS["resnet50"], label=DISPLAY_NAMES["resnet50"],
                      edgecolor="white", linewidth=0.5)

    # Annotate bars
    for bar in list(bars_eff) + list(bars_res):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.005,
                f"{h:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim([0.0, 1.15])
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Test-Set Metric Comparison: EfficientNetB0 vs ResNet50",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    _save_fig(fig, out_dir / "metrics_bar_comparison.png")


# ---------------------------------------------------------------------------
# Serialise & save results
# ---------------------------------------------------------------------------
def _metrics_for_json(m: dict) -> dict:
    """Strip internal plotting arrays before serialisation."""
    return {k: v for k, v in m.items() if not k.startswith("_")}


def save_individual_metrics(model_key: str, metrics: dict, inference_time_s: float,
                             results_dir: Path):
    """Writes per-model JSON to its own results sub-folder."""
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model":               DISPLAY_NAMES[model_key],
        "checkpoint":          CHECKPOINT_MAP[model_key],
        "class_mapping":       {"Normal": 0, "OSCC": 1},
        "evaluation_dataset":  str(Path(TEST_DIR)),
        "inference_time_s":    round(inference_time_s, 3),
        "metrics":             _metrics_for_json(metrics),
    }
    out_path = results_dir / "test_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)
    print(f"[Save] {DISPLAY_NAMES[model_key]} metrics → {out_path}")


def save_comparison_outputs(results: dict, out_dir: Path):
    """
    Writes the combined CSV and JSON comparison files.

    CSV columns: Model, Accuracy, Precision, Sensitivity, Specificity,
                 F1-Score, ROC-AUC, PR-AUC, TN, FP, FN, TP.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    combined_json = {}

    for model_key in ["efficientnetb0", "resnet50"]:
        m  = results[model_key]["metrics"]
        cm = m["confusion_matrix"]
        rows.append({
            "Model":        DISPLAY_NAMES[model_key],
            "Accuracy":     m["accuracy"],
            "Precision":    m["precision"],
            "Sensitivity":  m["sensitivity"],
            "Specificity":  m["specificity"],
            "F1-Score":     m["f1_score"],
            "ROC-AUC":      m["roc_auc"],
            "PR-AUC":       m["pr_auc"],
            "TN":           cm["TN"],
            "FP":           cm["FP"],
            "FN":           cm["FN"],
            "TP":           cm["TP"],
            "Total_Test":   m["support"]["total"],
        })
        combined_json[DISPLAY_NAMES[model_key]] = {
            "checkpoint":   CHECKPOINT_MAP[model_key],
            "class_mapping": {"Normal": 0, "OSCC": 1},
            "metrics":      _metrics_for_json(m),
        }

    df = pd.DataFrame(rows).set_index("Model")
    csv_path  = out_dir / "test_metrics_comparison.csv"
    json_path = out_dir / "test_metrics_comparison.json"
    df.to_csv(csv_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(combined_json, f, indent=4)
    print(f"[Save] Comparison CSV  → {csv_path}")
    print(f"[Save] Comparison JSON → {json_path}")
    return df


# ---------------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------------
def print_summary_table(df: pd.DataFrame):
    sep = "=" * 72
    print(f"\n{sep}")
    print("TEST-SET EVALUATION RESULTS  |  Normal=0 · OSCC=1")
    print(sep)
    print(df.to_string(float_format=lambda x: f"{x:.6f}" if isinstance(x, float) else str(x)))
    print(sep + "\n")


# ---------------------------------------------------------------------------
# Main evaluation pipeline
# ---------------------------------------------------------------------------
def evaluate(
    split_root:    str = "dataset/split",
    batch_size:    int = DEFAULT_BATCH_SIZE,
    threshold:     float = 0.5,
    project_root:  Path = PROJECT_ROOT,
):
    """
    Full evaluation pipeline:
      1. Verify test directory and checkpoint paths.
      2. For each architecture independently:
           a. Load checkpoint.
           b. Build architecture-correct test dataset (no shuffle, no train/val data).
           c. Collect sigmoid probabilities.
           d. Compute all metrics.
      3. Generate and save all plots.
      4. Write individual and comparison metric files.

    Args:
        split_root   : Root of the split dataset (default: 'dataset/split').
        batch_size   : Inference batch size.
        threshold    : Decision threshold for hard predictions (default: 0.5).
        project_root : Absolute path to the project root.
    """
    configure_gpu_memory()

    test_dir_abs = project_root / split_root / "test"
    if not test_dir_abs.exists():
        raise FileNotFoundError(
            f"Test directory not found: {test_dir_abs}\n"
            "Run src/split_dataset.py to create the split first."
        )

    # Confirm we are strictly using the test partition
    print("\n" + "=" * 72)
    print("ORAL CANCER CLASSIFICATION — TEST-SET EVALUATION")
    print("=" * 72)
    print(f"  Test directory      : {test_dir_abs}")
    print(f"  Class mapping       : Normal=0  |  OSCC=1")
    print(f"  Decision threshold  : {threshold}")
    print(f"  Batch size          : {batch_size}")
    print(f"  Shuffled            : NO (deterministic)")
    print("=" * 72)

    # Count test images per class
    n_normal = len(list((test_dir_abs / "Normal").glob("*.*")))
    n_oscc   = len(list((test_dir_abs / "OSCC").glob("*.*")))
    print(f"  Test images         : Normal={n_normal}  OSCC={n_oscc}  Total={n_normal+n_oscc}\n")

    comparison_dir_abs = project_root / COMPARISON_DIR

    results = {}

    # ----------------------------------------------------------------
    # Evaluate each model
    # ----------------------------------------------------------------
    for model_key in ["efficientnetb0", "resnet50"]:
        print(f"\n{'─'*72}")
        print(f"  Evaluating: {DISPLAY_NAMES[model_key]}")
        print(f"{'─'*72}")

        # 1. Load checkpoint
        model = load_checkpoint(model_key, project_root)

        # 2. Build test dataset with correct preprocessing (no shuffle)
        test_ds = get_dataset(
            directory  = str(test_dir_abs),
            batch_size = batch_size,
            shuffle    = False,
            model_name = model_key,
        )

        # 3. Collect predictions
        y_true, y_proba, infer_time = collect_predictions(model, test_ds, model_key)

        # 4. Compute metrics
        metrics = compute_metrics(y_true, y_proba, threshold=threshold)
        _attach_prc(metrics, y_true, y_proba)

        # 5. Print classification report for auditing
        y_pred = (y_proba >= threshold).astype(int)
        print(f"\n[Report] sklearn classification_report:\n")
        print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=6))

        # 6. Save individual metrics JSON
        ind_results_dir = project_root / RESULTS_MAP[model_key]
        save_individual_metrics(model_key, metrics, infer_time, ind_results_dir)

        # 7. Save individual confusion matrix
        plot_confusion_matrix(metrics["confusion_matrix"], model_key, comparison_dir_abs)

        # 8. Store for comparison plots
        results[model_key] = {
            "metrics":        metrics,
            "inference_time": infer_time,
        }

    # ----------------------------------------------------------------
    # Comparison plots (both models available)
    # ----------------------------------------------------------------
    print(f"\n{'─'*72}")
    print("  Generating comparison plots …")
    print(f"{'─'*72}")

    plot_confusion_matrices_side_by_side(results, comparison_dir_abs)
    plot_roc_curves(results, comparison_dir_abs)
    plot_pr_curves(results, comparison_dir_abs)
    plot_metrics_bar_chart(results, comparison_dir_abs)

    # ----------------------------------------------------------------
    # Save combined comparison CSVs / JSON
    # ----------------------------------------------------------------
    df = save_comparison_outputs(results, comparison_dir_abs)

    # ----------------------------------------------------------------
    # Terminal summary
    # ----------------------------------------------------------------
    print_summary_table(df)

    print(f"[Done] All evaluation artefacts saved under:")
    print(f"       results/efficientnetb0/   – individual EfficientNetB0 metrics")
    print(f"       results/resnet50/         – individual ResNet50 metrics")
    print(f"       results/comparison/       – plots & comparison tables")

    return results


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate saved EfficientNetB0 and ResNet50 checkpoints "
            "on the held-out test set."
        )
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help=f"Inference batch size (default: {DEFAULT_BATCH_SIZE})"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Decision threshold for OSCC (default: 0.5)"
    )
    parser.add_argument(
        "--split-root", type=str, default="dataset/split",
        help="Root directory of the dataset split (default: dataset/split)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        split_root = args.split_root,
        batch_size = args.batch_size,
        threshold  = args.threshold,
    )
