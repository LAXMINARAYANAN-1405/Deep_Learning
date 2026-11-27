"""
src/train_resnet50.py

Independent training module for ResNet50 on oral cancer histopathology classification.
Adheres strictly to the project requirements:
1. Imports build_resnet50() from src/models.py.
2. Loads train and validation datasets from src/dataset_loader.py (model_name="resnet50").
3. Configurable batch size (default: 16, fallbacks: 8 or 4).
4. Maximum 20 epochs.
5. EarlyStopping on val_loss with patience=5 and restore_best_weights=True.
6. ModelCheckpoint saving the best model based on val_loss under models/resnet50/.
7. Evaluates epoch-wise: loss, accuracy, precision, recall, and AUC.
8. Saves epoch history to results/resnet50/training_history.csv.
9. Generates separate training/validation curves for loss and accuracy.
10. Saves training duration, total epochs, and best epoch in a summary file.
11. Preserves existing preprocessing; does not modify dataset, architecture, or test set.
12. Configures GPU memory safely.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Safe environment setup
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from src.models import build_resnet50
from src.dataset_loader import get_dataset, DEFAULT_BATCH_SIZE

import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt


def configure_gpu_memory():
    """Configures dynamic GPU memory growth to prevent OOM errors on RTX 2050 (4 GB)."""
    try:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"[GPU] Detected {len(gpus)} GPU(s). Dynamic memory growth enabled.")
        else:
            print("[GPU] No physical GPU detected. Running in CPU mode.")
    except Exception as e:
        print(f"[GPU Warning] Memory growth configuration encountered: {e}")


def plot_and_save_curves(history_df, output_dir):
    """
    Generates and saves separate high-resolution training and validation
    curves for accuracy and loss.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    epochs = history_df["epoch"]

    # 1. Accuracy Curve
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, history_df["accuracy"], "b-o", label="Training Accuracy", linewidth=2)
    plt.plot(epochs, history_df["val_accuracy"], "r--s", label="Validation Accuracy", linewidth=2)
    plt.title("ResNet50: Training vs. Validation Accuracy", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.ylim([0.0, 1.05])
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11, loc="lower right")
    plt.tight_layout()
    acc_path = out_path / "accuracy_curve.png"
    plt.savefig(acc_path, dpi=300)
    plt.close()
    print(f"[Output] Accuracy curve saved to: {acc_path}")

    # 2. Loss Curve
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, history_df["loss"], "b-o", label="Training Loss", linewidth=2)
    plt.plot(epochs, history_df["val_loss"], "r--s", label="Validation Loss", linewidth=2)
    plt.title("ResNet50: Training vs. Validation Loss", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Binary Cross-Entropy Loss", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11, loc="upper right")
    plt.tight_layout()
    loss_path = out_path / "loss_curve.png"
    plt.savefig(loss_path, dpi=300)
    plt.close()
    print(f"[Output] Loss curve saved to: {loss_path}")


def train_resnet50(
    split_root="dataset/split",
    models_dir="models/resnet50",
    results_dir="results/resnet50",
    batch_size=DEFAULT_BATCH_SIZE,
    max_epochs=20,
    learning_rate=0.0001,
    patience=5,
    dry_run=False
):
    """
    Executes the training workflow for ResNet50.

    Args:
        split_root (str): Root directory containing train/ and val/ splits.
        models_dir (str): Output folder for model checkpoints.
        results_dir (str): Output folder for metrics, history CSV, and graphs.
        batch_size (int): Training batch size (default: 16).
        max_epochs (int): Maximum training epochs (default: 20).
        learning_rate (float): Adam optimizer initial learning rate (default: 0.0001).
        patience (int): Early stopping patience epochs (default: 5).
        dry_run (bool): If True, loads datasets and model and verifies pipeline without training.

    Returns:
        dict: Training execution summary.
    """
    configure_gpu_memory()

    split_path = Path(split_root)
    train_dir = split_path / "train"
    val_dir = split_path / "val"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"Split directories not found under '{split_root}'. Run src/split_dataset.py first.")

    models_path = Path(models_dir)
    results_path = Path(results_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    results_path.mkdir(parents=True, exist_ok=True)

    # 1. Load Datasets
    print("\n" + "=" * 70)
    print("STEP 1: Loading Datasets for ResNet50")
    print(f"  Batch size   : {batch_size}")
    print(f"  Source path  : {split_path.resolve()}")
    print("=" * 70)

    train_ds = get_dataset(
        train_dir,
        batch_size=batch_size,
        shuffle=True,
        seed=42,
        model_name="resnet50"
    )

    val_ds = get_dataset(
        val_dir,
        batch_size=batch_size,
        shuffle=False,
        seed=42,
        model_name="resnet50"
    )

    # 2. Build Model with Comprehensive Metrics
    print("\n" + "=" * 70)
    print("STEP 2: Initializing ResNet50 Architecture")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Backbone     : Frozen (ImageNet pretrained)")
    print("=" * 70)

    model = build_resnet50(
        learning_rate=learning_rate,
        print_summary=False
    )

    # Re-compile with all required metrics: accuracy, precision, recall, and AUC
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )

    # 3. Dry-Run Verification Check
    print("\n[Verification] Inspecting first batch from validation dataset...")
    for sample_images, sample_labels in val_ds.take(1):
        print(f"  Batch Image Tensor Shape: {sample_images.shape} (dtype: {sample_images.dtype})")
        print(f"  Batch Label Tensor Shape: {sample_labels.shape} (values: {sample_labels.numpy().flatten()[:4]}...)")
        test_pred = model(sample_images[:2], training=False)
        print(f"  Forward Pass Output Shape: {test_pred.shape} (sample prediction: {test_pred.numpy().flatten()})")
        print("  -> Data loader and model forward pass verified successfully.")

    if dry_run:
        print("\n[Dry Run Complete] Model and dataset verified. Training was NOT initiated per constraints.")
        return {"status": "verified", "model": model.name, "batch_size": batch_size}

    # 4. Training Callbacks
    best_model_file = str(models_path / "resnet50_best.keras")
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_model_file,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]

    print("\n" + "=" * 70)
    print("STEP 3: Initiating Model Training")
    print(f"  Max Epochs : {max_epochs}")
    print(f"  Patience   : {patience}")
    print(f"  Checkpoint : {best_model_file}")
    print("=" * 70)

    start_time = time.time()
    try:
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=max_epochs,
            callbacks=callbacks,
            verbose=1
        )
    except Exception as e:
        print(f"\n[Training Error] Training failed: {e}")
        print("Suggestion: If out-of-memory occurred, rerun with --batch-size 8 or --batch-size 4.")
        raise e

    elapsed_time = time.time() - start_time
    completed_epochs = len(history.history["loss"])
    best_epoch = int(history.history["val_loss"].index(min(history.history["val_loss"])) + 1)

    # 5. Save History CSV
    history_dict = {"epoch": list(range(1, completed_epochs + 1))}
    for key, values in history.history.items():
        history_dict[key] = values
    history_df = pd.DataFrame(history_dict)

    history_csv = results_path / "training_history.csv"
    history_df.to_csv(history_csv, index=False)
    print(f"\n[Output] Epoch history CSV saved to: {history_csv}")

    # 6. Generate Curves
    plot_and_save_curves(history_df, results_path)

    # 7. Save Training Summary
    best_val_idx = best_epoch - 1
    summary = {
        "model_architecture": "ResNet50",
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "completed_epochs": completed_epochs,
        "best_epoch": best_epoch,
        "training_duration_seconds": round(elapsed_time, 2),
        "training_duration_minutes": round(elapsed_time / 60, 2),
        "best_epoch_metrics": {
            "val_loss": float(history.history["val_loss"][best_val_idx]),
            "val_accuracy": float(history.history["val_accuracy"][best_val_idx]),
            "val_precision": float(history.history["val_precision"][best_val_idx]),
            "val_recall": float(history.history["val_recall"][best_val_idx]),
            "val_auc": float(history.history["val_auc"][best_val_idx])
        },
        "checkpoint_file": best_model_file,
        "history_file": str(history_csv)
    }

    summary_file = results_path / "training_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    print(f"[Output] Training summary saved to: {summary_file}")

    print("\n" + "=" * 70)
    print("TRAINING RUN COMPLETE")
    print(f"  Duration    : {summary['training_duration_minutes']} minutes")
    print(f"  Best Epoch  : #{best_epoch}")
    print(f"  Best Val Acc: {summary['best_epoch_metrics']['val_accuracy']:.4f}")
    print(f"  Best Val AUC: {summary['best_epoch_metrics']['val_auc']:.4f}")
    print("=" * 70)

    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Train ResNet50 for Oral Cancer Classification")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size (default: 16)")
    parser.add_argument("--epochs", type=int, default=20, help="Max training epochs (default: 20)")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate (default: 0.0001)")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (default: 5)")
    parser.add_argument("--dry-run", action="store_true", help="Verify datasets and model without starting training")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_resnet50(
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        learning_rate=args.lr,
        patience=args.patience,
        dry_run=args.dry_run
    )
