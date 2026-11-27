"""
src/train_efficientnetb0.py

Independent training module for EfficientNetB0 on oral cancer histopathology classification.
Configured for faculty demonstration and empirical training.

Features:
- `--demo` / `--info`: Displays comprehensive architecture, dataset, and training specifications without training.
- `--dry-run`: Verifies dataset batch loading and model forward pass without training.
- Interactive training confirmation prompt to prevent accidental execution.
- EarlyStopping (patience=5, restore_best_weights=True) and ModelCheckpoint on val_loss.
- Evaluates epoch-wise: loss, accuracy, precision, recall, and AUC.
- Generates CSV history, accuracy/loss curves, and summary JSON under results/efficientnetb0/.
- Saves optimal weights to models/efficientnetb0/efficientnetb0_best.keras.
- Strictly keeps the test dataset isolated.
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

from src.models import build_efficientnetb0
from src.dataset_loader import get_dataset, DEFAULT_BATCH_SIZE

import tensorflow as tf

# Fix Keras 2.10 EagerTensor JSON serialization bug during model.save / ModelCheckpoint
from keras.saving.saved_model import json_utils
_orig_get_json_type = json_utils.get_json_type

def _custom_get_json_type(obj):
    if tf.is_tensor(obj):
        return obj.numpy().tolist() if hasattr(obj, "numpy") else None
    return _orig_get_json_type(obj)

json_utils.get_json_type = _custom_get_json_type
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


def display_faculty_demo(split_root="dataset/split", batch_size=DEFAULT_BATCH_SIZE, max_epochs=20, lr=0.0001, patience=5):
    """
    Displays a comprehensive project and training overview suitable for
    faculty review and demonstration, without modifying any files or starting training.
    """
    split_path = Path(split_root)
    
    # Calculate dataset counts safely without loading into TensorFlow
    def count_images(split_name):
        p = split_path / split_name
        if not p.exists():
            return 0, 0, 0
        norm_cnt = len([f for f in (p / "Normal").glob("*") if f.is_file() and not f.name.startswith(".")])
        oscc_cnt = len([f for f in (p / "OSCC").glob("*") if f.is_file() and not f.name.startswith(".")])
        return norm_cnt, oscc_cnt, norm_cnt + oscc_cnt

    train_n, train_o, train_tot = count_images("train")
    val_n, val_o, val_tot = count_images("val")
    test_n, test_o, test_tot = count_images("test")
    grand_total = train_tot + val_tot + test_tot

    print("\n" + "=" * 80)
    print("CAPSTONE RESEARCH DEMONSTRATION: EfficientNetB0 Training Pipeline")
    print("=" * 80)
    print("Project     : Comparative Reliability & Explainability in Oral Cancer Classification")
    print("Institution : Saveetha School of Engineering, Dept. of AI & DS")
    print("Candidate   : Laxmi Narayanan D | Supervisor: Dr. A Rama")
    print("=" * 80)

    print("\n1. MODEL ARCHITECTURE & COMPONENT SPECIFICATIONS")
    print("   - Model Name             : EfficientNetB0_OralCancer")
    print("   - Convolutional Backbone : Pretrained ImageNet EfficientNetB0 (Initially Frozen)")
    print("   - Input Image Dimensions : 224 x 224 x 3 (RGB, pixel range [0.0, 255.0])")
    print("   - Normalization Strategy : Native Keras EfficientNet internal rescaling layers")
    print("   - Classification Head    : GlobalAveragePooling2D")
    print("                              -> Dense(128, activation='relu')")
    print("                              -> Dropout(rate=0.4)")
    print("                              -> Dense(1, activation='sigmoid')")
    print("   - Total Parameters       : 4,213,668")
    print("   - Trainable Parameters   : 164,097 (Standardized Classification Head)")
    print("   - Non-Trainable Params   : 4,049,571 (ImageNet Feature Extractor)")

    print("\n2. DATASET PARTITIONING & LEAKAGE PREVENTION")
    print(f"   - Target Binary Classes  : Normal (Label: 0), OSCC (Label: 1)")
    print(f"   - Training Partition     : {train_tot:,} images ({train_tot/grand_total*100:.2f}%) [Normal: {train_n:,}, OSCC: {train_o:,}] (Shuffled, seed=42)")
    print(f"   - Validation Partition   : {val_tot:,} images ({val_tot/grand_total*100:.2f}%) [Normal: {val_n:,}, OSCC: {val_o:,}] (Deterministic)")
    print(f"   - Test Partition         : {test_tot:,} images ({test_tot/grand_total*100:.2f}%) [Normal: {test_n:,}, OSCC: {test_o:,}] (Strictly Untouched)")
    print(f"   - Total Clean Dataset    : {grand_total:,} high-resolution oral histopathology tiles")
    print(f"   - Leakage Prevention    : Exact duplicate SHA-256 cluster isolation (0 duplicate groups cross splits)")

    print("\n3. HYPERPARAMETERS & TRAINING CONFIGURATION")
    print(f"   - Optimizer              : Adam")
    print(f"   - Initial Learning Rate  : {lr}")
    print(f"   - Loss Function          : Binary Cross-Entropy")
    print(f"   - Batch Size             : {batch_size} (Configurable to 8 or 4 for RTX 2050 4GB VRAM)")
    print(f"   - Maximum Epochs         : {max_epochs}")
    print(f"   - Early Stopping Policy  : Monitor 'val_loss', patience = {patience}, restore_best_weights = True")
    print(f"   - Tracked Epoch Metrics  : Loss, Accuracy, Precision, Recall, and AUC")

    print("\n4. PLANNED ARTIFACT OUTPUT PATHS")
    print("   - Optimal Checkpoint     : models/efficientnetb0/efficientnetb0_best.keras")
    print("   - Epoch Metrics CSV      : results/efficientnetb0/training_history.csv")
    print("   - Accuracy Graph Curve   : results/efficientnetb0/accuracy_curve.png")
    print("   - Loss Graph Curve       : results/efficientnetb0/loss_curve.png")
    print("   - Run Summary JSON       : results/efficientnetb0/training_summary.json")
    print("=" * 80 + "\n")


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
    plt.title("EfficientNetB0: Training vs. Validation Accuracy", fontsize=14, fontweight="bold")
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
    plt.title("EfficientNetB0: Training vs. Validation Loss", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Binary Cross-Entropy Loss", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11, loc="upper right")
    plt.tight_layout()
    loss_path = out_path / "loss_curve.png"
    plt.savefig(loss_path, dpi=300)
    plt.close()
    print(f"[Output] Loss curve saved to: {loss_path}")


def train_efficientnetb0(
    split_root="dataset/split",
    models_dir="models/efficientnetb0",
    results_dir="results/efficientnetb0",
    batch_size=DEFAULT_BATCH_SIZE,
    max_epochs=20,
    learning_rate=0.0001,
    patience=5,
    dry_run=False,
    skip_confirmation=False
):
    """
    Executes the training workflow for EfficientNetB0.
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

    # 1. Load Datasets (Train and Val ONLY; Test is never accessed)
    print("\n" + "=" * 70)
    print("STEP 1: Loading Datasets for EfficientNetB0")
    print(f"  Batch size   : {batch_size}")
    print(f"  Source path  : {split_path.resolve()}")
    print("=" * 70)

    train_ds = get_dataset(
        train_dir,
        batch_size=batch_size,
        shuffle=True,
        seed=42,
        model_name="efficientnetb0"
    )

    val_ds = get_dataset(
        val_dir,
        batch_size=batch_size,
        shuffle=False,
        seed=42,
        model_name="efficientnetb0"
    )

    # 2. Build Model with Comprehensive Metrics
    print("\n" + "=" * 70)
    print("STEP 2: Initializing EfficientNetB0 Architecture")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Backbone     : Frozen (ImageNet pretrained)")
    print("=" * 70)

    model = build_efficientnetb0(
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

    # 4. Accidental Training Prevention Confirmation Prompt
    if not skip_confirmation:
        print("\n" + "!" * 70)
        print("ATTENTION: You are about to initiate full model training for EfficientNetB0.")
        print(f"  Max Epochs : {max_epochs}")
        print(f"  Batch Size : {batch_size}")
        print(f"  Output Dir : {results_path.resolve()}")
        print("!" * 70)
        try:
            user_response = input("Do you want to proceed with full training now? [y/N]: ").strip().lower()
            if user_response not in ["y", "yes"]:
                print("\n[Aborted] Training execution was canceled by the user.")
                return {"status": "canceled"}
        except (EOFError, KeyboardInterrupt):
            print("\n[Aborted] Non-interactive session detected without explicit confirmation.")
            return {"status": "aborted"}

    # 5. Training Callbacks
    best_model_file = str(models_path / "efficientnetb0_best.keras")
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

    # 6. Save History CSV
    history_dict = {"epoch": list(range(1, completed_epochs + 1))}
    for key, values in history.history.items():
        history_dict[key] = values
    history_df = pd.DataFrame(history_dict)

    history_csv = results_path / "training_history.csv"
    history_df.to_csv(history_csv, index=False)
    print(f"\n[Output] Epoch history CSV saved to: {history_csv}")

    # 7. Generate Curves
    plot_and_save_curves(history_df, results_path)

    # 8. Save Training Summary
    best_val_idx = best_epoch - 1
    summary = {
        "model_architecture": "EfficientNetB0",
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
    parser = argparse.ArgumentParser(description="Train EfficientNetB0 for Oral Cancer Classification")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size (default: 16)")
    parser.add_argument("--epochs", type=int, default=20, help="Max training epochs (default: 20)")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate (default: 0.0001)")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (default: 5)")
    parser.add_argument("--dry-run", action="store_true", help="Verify datasets and model without starting training")
    parser.add_argument("--demo", "--info", action="store_true", dest="demo", help="Display faculty demonstration summary without training")
    parser.add_argument("--yes", "-y", action="store_true", dest="skip_confirmation", help="Bypass interactive training confirmation prompt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.demo:
        display_faculty_demo(
            batch_size=args.batch_size,
            max_epochs=args.epochs,
            lr=args.lr,
            patience=args.patience
        )
    else:
        train_efficientnetb0(
            batch_size=args.batch_size,
            max_epochs=args.epochs,
            learning_rate=args.lr,
            patience=args.patience,
            dry_run=args.dry_run,
            skip_confirmation=args.skip_confirmation
        )
