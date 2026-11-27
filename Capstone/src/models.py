"""
src/models.py

Transfer learning model architectures for oral cancer histopathology classification.
Implements:
1. EfficientNetB0 (Compound scaling backbone, frozen) + Classification Head.
2. ResNet50 (Residual connection backbone, frozen) + Identical Classification Head.

Classification Head Architecture (Identical for fair comparison):
- GlobalAveragePooling2D
- Dense(128, activation='relu')
- Dropout(0.4)
- Dense(1, activation='sigmoid')

Compilation Settings:
- Loss: Binary Cross-Entropy
- Optimizer: Adam (initial learning_rate = 0.0001)
- Metric: Accuracy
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

# Ensure Keras model weight loader uses the local workspace cache
from keras.utils import data_utils
_workspace_cache = os.path.abspath('models/.keras')
os.makedirs(_workspace_cache, exist_ok=True)
_orig_get_file = data_utils.get_file

def _workspace_get_file(*args, **kwargs):
    if kwargs.get('cache_dir') is None:
        kwargs['cache_dir'] = _workspace_cache
    return _orig_get_file(*args, **kwargs)

data_utils.get_file = _workspace_get_file

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

# Fix Keras 2.10 EagerTensor JSON serialization bug during model.save / ModelCheckpoint
# EfficientNetB0 includes an internal Rescaling layer whose scale attribute is stored as an EagerTensor
from keras.saving.saved_model import json_utils
_orig_get_json_type = json_utils.get_json_type

def _custom_get_json_type(obj):
    if tf.is_tensor(obj):
        return obj.numpy().tolist() if hasattr(obj, "numpy") else None
    return _orig_get_json_type(obj)

json_utils.get_json_type = _custom_get_json_type

INPUT_SHAPE = (224, 224, 3)
DEFAULT_LEARNING_RATE = 0.0001


def build_classification_head(base_features, name_prefix=""):
    """
    Constructs the standardized classification head:
    GlobalAveragePooling2D -> Dense(128, ReLU) -> Dropout(0.4) -> Dense(1, Sigmoid).

    Args:
        base_features (tf.Tensor): Output tensor from the convolutional backbone.
        name_prefix (str): Optional prefix for layer naming.

    Returns:
        tf.Tensor: Output probability tensor of shape (batch_size, 1).
    """
    x = tf.keras.layers.GlobalAveragePooling2D(name=f"{name_prefix}global_avg_pool")(base_features)
    x = tf.keras.layers.Dense(128, activation="relu", name=f"{name_prefix}dense_128")(x)
    x = tf.keras.layers.Dropout(0.4, name=f"{name_prefix}dropout_0.4")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name=f"{name_prefix}prediction_binary")(x)
    return outputs


def build_efficientnetb0(
    input_shape=INPUT_SHAPE,
    weights="imagenet",
    learning_rate=DEFAULT_LEARNING_RATE,
    print_summary=False
):
    """
    Constructs and compiles the EfficientNetB0 binary classification model.

    Args:
        input_shape (tuple): Spatial and channel dimensions (default: 224x224x3).
        weights (str): Pretrained weight initialization ('imagenet').
        learning_rate (float): Initial Adam learning rate (default: 0.0001).
        print_summary (bool): Whether to print the model summary.

    Returns:
        tf.keras.Model: Compiled Keras model with frozen backbone.
    """
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # Pretrained ImageNet backbone
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=input_shape
    )
    # Initially freeze all backbone parameters
    backbone.trainable = False

    # Connect backbone with training=False to keep BatchNorm in inference mode
    features = backbone(inputs, training=False)

    # Standard classification head
    outputs = build_classification_head(features, name_prefix="eff_")

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="EfficientNetB0_OralCancer")

    # Compile with binary cross-entropy, Adam optimizer, and accuracy
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"]
    )

    if print_summary:
        print("=" * 70)
        print("MODEL SUMMARY: EfficientNetB0 (Oral Cancer)")
        print("=" * 70)
        model.summary()
        total_p = model.count_params()
        trainable_p = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
        non_trainable_p = sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights)
        print(f"\nParameter Breakdown: Total={total_p:,} | Trainable={trainable_p:,} | Non-trainable={non_trainable_p:,}\n")

    return model


def build_resnet50(
    input_shape=INPUT_SHAPE,
    weights="imagenet",
    learning_rate=DEFAULT_LEARNING_RATE,
    print_summary=False
):
    """
    Constructs and compiles the ResNet50 binary classification model.

    Args:
        input_shape (tuple): Spatial and channel dimensions (default: 224x224x3).
        weights (str): Pretrained weight initialization ('imagenet').
        learning_rate (float): Initial Adam learning rate (default: 0.0001).
        print_summary (bool): Whether to print the model summary.

    Returns:
        tf.keras.Model: Compiled Keras model with frozen backbone.
    """
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # Pretrained ImageNet backbone
    backbone = tf.keras.applications.ResNet50(
        include_top=False,
        weights=weights,
        input_shape=input_shape
    )
    # Initially freeze all backbone parameters
    backbone.trainable = False

    # Connect backbone with training=False to keep BatchNorm in inference mode
    features = backbone(inputs, training=False)

    # Standard classification head (identical to EfficientNetB0)
    outputs = build_classification_head(features, name_prefix="res_")

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ResNet50_OralCancer")

    # Compile with binary cross-entropy, Adam optimizer, and accuracy
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"]
    )

    if print_summary:
        print("=" * 70)
        print("MODEL SUMMARY: ResNet50 (Oral Cancer)")
        print("=" * 70)
        model.summary()
        total_p = model.count_params()
        trainable_p = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
        non_trainable_p = sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights)
        print(f"\nParameter Breakdown: Total={total_p:,} | Trainable={trainable_p:,} | Non-trainable={non_trainable_p:,}\n")

    return model


if __name__ == "__main__":
    print("Testing model builders for Oral Cancer Classification...\n")
    eff_model = build_efficientnetb0(print_summary=True)
    res_model = build_resnet50(print_summary=True)
    print("Both architectures successfully built and verified!")
