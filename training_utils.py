"""Shared training code: MobileNetV2 transfer learning with augmentation,
class weights, early stopping and optional fine-tuning."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

SEED = 123
BATCH_SIZE = 32


def load_split(data_dir, img_size, class_names=None, validation_split=0.2):
    """Return (train_ds, val_ds, class_names) using a fixed seed."""
    kwargs = dict(
        validation_split=validation_split,
        seed=SEED,
        image_size=img_size,
        batch_size=BATCH_SIZE,
    )
    if class_names:
        kwargs["class_names"] = class_names
    train_ds = tf.keras.utils.image_dataset_from_directory(data_dir, subset="training", **kwargs)
    val_ds = tf.keras.utils.image_dataset_from_directory(data_dir, subset="validation", **kwargs)
    return train_ds, val_ds, train_ds.class_names


def compute_class_weights(train_ds, num_classes):
    """Inverse-frequency class weights, to help with imbalanced classes."""
    counts = Counter()
    for _, labels in train_ds.unbatch():
        counts[int(labels)] += 1
    total = sum(counts.values())
    return {i: total / (num_classes * max(counts[i], 1)) for i in range(num_classes)}


def build_model(img_size, num_classes):
    """Augmentation -> rescale -> frozen MobileNetV2 -> classifier head.

    Augmentation layers are only active during training; at inference they
    are skipped, and the Rescaling layer keeps raw 0-255 input working.
    """
    augmentation = models.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.2),
            layers.RandomBrightness(0.2, value_range=(0, 255)),
            layers.RandomContrast(0.2),
        ],
        name="augmentation",
    )
    base = MobileNetV2(input_shape=(*img_size, 3), include_top=False, weights="imagenet")
    base.trainable = False

    inputs = layers.Input(shape=(*img_size, 3))
    x = augmentation(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs)
    return model, base


def compile_model(model, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def train(model, base, train_ds, val_ds, class_weight, epochs, fine_tune_epochs, unfreeze_layers):
    """Stage 1: train the head. Stage 2 (optional): fine-tune the top layers."""
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    compile_model(model, 1e-3)
    model.fit(train_ds, validation_data=val_ds, epochs=epochs,
              class_weight=class_weight, callbacks=callbacks)

    if fine_tune_epochs > 0:
        base.trainable = True
        for layer in base.layers[:-unfreeze_layers]:
            layer.trainable = False
        # BatchNorm layers stay frozen for stable fine-tuning.
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
        compile_model(model, 1e-5)
        model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs,
                  class_weight=class_weight, callbacks=callbacks)
    return model


def save_class_names(path, class_names):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(list(class_names), file)
