"""
src/dataset_loader.py

TensorFlow data loading and preprocessing pipeline for oral cancer classification.
Provides standardized, high-throughput tf.data.Dataset pipelines for:
- EfficientNetB0: Raw RGB pixel values in [0, 255] (processed internally by model).
- ResNet50: Zero-centered BGR pixel values via tf.keras.applications.resnet50.preprocess_input.

Features:
- Fixed binary label assignment: Normal = 0, OSCC = 1.
- Dynamic resizing to 224x224 RGB.
- Shuffling enabled only for training data (seed=42).
- Validation and test datasets are deterministic and unshuffled.
- Configurable batch size (default: 16, fallbacks: 8 or 4 for VRAM limits).
- High-throughput prefetching enabled via tf.data.AUTOTUNE.
"""

import os
import sys
from pathlib import Path

# Environment setup to ensure clean TensorFlow 2.10 operation across library versions
_user_site = os.path.expanduser(r"~\AppData\Roaming\Python\Python310\site-packages")
_sys_site = r"C:\Program Files\Python310\lib\site-packages"

if _user_site in sys.path and _sys_site in sys.path:
    import numpy as np  # Load numpy 1.26.4 from user site
    sys.path.remove(_user_site)
    import google.protobuf  # Load protobuf 3.19.6 from system site
    sys.path.insert(1, _user_site)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet50_preprocess_input

CLASS_NAMES = ['Normal', 'OSCC']  # Normal = 0, OSCC = 1
IMAGE_SIZE = (224, 224)
DEFAULT_BATCH_SIZE = 16
AUTOTUNE = tf.data.AUTOTUNE


def get_dataset(
    directory,
    batch_size=DEFAULT_BATCH_SIZE,
    shuffle=False,
    seed=42,
    model_name="efficientnetb0"
):
    """
    Creates an optimized tf.data.Dataset from a directory of images.

    Args:
        directory (str or Path): Path to split directory containing 'Normal' and 'OSCC' folders.
        batch_size (int): Number of images per batch (e.g. 16, 8, or 4).
        shuffle (bool): Whether to shuffle the dataset. Enabled only for training.
        seed (int): Random seed for reproducible shuffling.
        model_name (str): Target architecture ('efficientnetb0' or 'resnet50').

    Returns:
        tf.data.Dataset: Batched, preprocessed, and prefetched dataset.
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Split directory '{dir_path}' does not exist.")

    # Load raw image dataset (resizes to 224x224, outputs RGB float32 in [0, 255])
    ds = tf.keras.utils.image_dataset_from_directory(
        dir_path,
        labels='inferred',
        label_mode='binary',
        class_names=CLASS_NAMES,
        color_mode='rgb',
        batch_size=batch_size,
        image_size=IMAGE_SIZE,
        shuffle=shuffle,
        seed=seed if shuffle else None,
        interpolation='bilinear'
    )

    norm_model = model_name.strip().lower()

    if norm_model == "resnet50":
        # ResNet50 expects BGR zero-centered ImageNet mean subtraction
        ds = ds.map(
            lambda x, y: (resnet50_preprocess_input(x), y),
            num_parallel_calls=AUTOTUNE
        )
    elif norm_model in ["efficientnetb0", "efficientnet"]:
        # Standard Keras EfficientNetB0 has internal Rescaling/Normalization layers;
        # inputs are kept in raw [0, 255] RGB float32 range.
        pass
    else:
        raise ValueError(f"Unsupported model_name '{model_name}'. Choose 'efficientnetb0' or 'resnet50'.")

    # Enable prefetching for optimal GPU/CPU streaming
    ds = ds.prefetch(buffer_size=AUTOTUNE)
    return ds


def load_all_datasets(
    split_root="dataset/split",
    model_name="efficientnetb0",
    batch_size=DEFAULT_BATCH_SIZE,
    seed=42
):
    """
    Loads train, validation, and test datasets for the designated architecture.

    Args:
        split_root (str or Path): Root path containing 'train', 'val', and 'test' subdirectories.
        model_name (str): 'efficientnetb0' or 'resnet50'.
        batch_size (int): Batch size (default: 16).
        seed (int): Random seed for training data shuffle (default: 42).

    Returns:
        tuple: (train_ds, val_ds, test_ds)
    """
    split_path = Path(split_root)
    train_dir = split_path / "train"
    val_dir = split_path / "val"
    test_dir = split_path / "test"

    for d in [train_dir, val_dir, test_dir]:
        if not d.exists():
            raise FileNotFoundError(f"Required split folder '{d}' not found. Please run src/split_dataset.py first.")

    print(f"Loading datasets for [{model_name.upper()}] with batch_size={batch_size}...")

    # Training: shuffled with fixed seed
    train_ds = get_dataset(
        train_dir,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        model_name=model_name
    )

    # Validation: deterministic, unshuffled
    val_ds = get_dataset(
        val_dir,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
        model_name=model_name
    )

    # Test: deterministic, unshuffled
    test_ds = get_dataset(
        test_dir,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
        model_name=model_name
    )

    return train_ds, val_ds, test_ds


if __name__ == "__main__":
    # Self-test diagnostic when executed directly
    print("Testing data loader for EfficientNetB0:")
    train_eff, val_eff, test_eff = load_all_datasets(model_name="efficientnetb0", batch_size=16)
    for img_batch, lbl_batch in val_eff.take(1):
        print(f"  EfficientNet batch - Images: {img_batch.shape}, dtype: {img_batch.dtype}, min: {float(tf.reduce_min(img_batch)):.1f}, max: {float(tf.reduce_max(img_batch)):.1f}")
        print(f"  Labels: {lbl_batch.shape}, values: {lbl_batch.numpy().flatten()[:4]}")

    print("\nTesting data loader for ResNet50:")
    train_res, val_res, test_res = load_all_datasets(model_name="resnet50", batch_size=16)
    for img_batch, lbl_batch in val_res.take(1):
        print(f"  ResNet50 batch     - Images: {img_batch.shape}, dtype: {img_batch.dtype}, min: {float(tf.reduce_min(img_batch)):.1f}, max: {float(tf.reduce_max(img_batch)):.1f}")
        print(f"  Labels: {lbl_batch.shape}, values: {lbl_batch.numpy().flatten()[:4]}")

    print("\nAll data loaders verified successfully!")
