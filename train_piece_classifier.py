"""Train the 13-class Chess Piece Classifier (MobileNetV2 transfer learning).

Reads square crops from ``piece_dataset/{train,val}/<label>/`` (created by the
web app's Training photos tab or ``collect_piece_data.py``) and writes:
  - ``models/piece_classifier.keras`` (used by the live web app)
  - ``models/piece_classifier.h5``    (compatible with legacy scripts)
  - ``models/piece_classifier_meta.json``
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2

DATA_DIR = Path("piece_dataset")
MODELS_DIR = Path("models")
IMG_SIZE = (96, 96)
BATCH_SIZE = 32
EPOCHS = 35
FINE_TUNE_EPOCHS = 25
LEARNING_RATE = 1e-3

CLASSES = ["wp", "wn", "wb", "wr", "wq", "wk",
           "bp", "bn", "bb", "br", "bq", "bk", "empty"]
NUM_CLASSES = len(CLASSES)


def create_model():
    """Create MobileNetV2 transfer-learning model for 96x96 RGB crops."""
    base_model = MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs), base_model


def _augment(image, label):
    """Light geometric + lighting augmentation (keep upright orientation)."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.18 * 255.0)
    image = tf.image.random_contrast(image, lower=0.82, upper=1.18)
    # Random small crop/pad shift (~6%)
    pad = 6
    padded = tf.image.resize_with_crop_or_pad(image, IMG_SIZE[0] + 2 * pad, IMG_SIZE[1] + 2 * pad)
    image = tf.image.random_crop(padded, size=[tf.shape(image)[0], IMG_SIZE[0], IMG_SIZE[1], 3])
    image = tf.clip_by_value(image, 0.0, 255.0)
    return image, label


def compute_class_weights(train_dir):
    """Smoothed inverse-sqrt class weights so rare pieces aren't drowned out."""
    counts = []
    for cls in CLASSES:
        d = Path(train_dir) / cls
        n = sum(1 for p in d.glob("*") if p.is_file()) if d.exists() else 0
        counts.append(max(1, n))
    total = sum(counts)
    raw = [(total / (NUM_CLASSES * c)) ** 0.5 for c in counts]
    mean_w = sum(raw) / len(raw)
    return {i: float(min(6.0, w / mean_w)) for i, w in enumerate(raw)}, dict(zip(CLASSES, counts))


def load_data():
    """Load train and val datasets from ``piece_dataset/{train,val}``."""
    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "val"
    train_raw = keras.utils.image_dataset_from_directory(
        str(train_dir),
        labels="inferred",
        label_mode="categorical",
        class_names=CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=42,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        str(val_dir),
        labels="inferred",
        label_mode="categorical",
        class_names=CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    class_weights, train_counts = compute_class_weights(train_dir)
    val_counts = {
        cls: (sum(1 for p in (val_dir / cls).glob("*") if p.is_file()) if (val_dir / cls).exists() else 0)
        for cls in CLASSES
    }
    print(f"Training samples: {sum(train_counts.values())}  {train_counts}")
    print(f"Validation samples: {sum(val_counts.values())}  {val_counts}")

    autotune = tf.data.AUTOTUNE
    train_ds = train_raw.map(_augment, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    return train_ds, val_ds, class_weights, train_counts, val_counts


def plot_training_history(history_dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history_dict["accuracy"], label="Train")
    ax1.plot(history_dict["val_accuracy"], label="Val")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Model Accuracy")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history_dict["loss"], label="Train")
    ax2.plot(history_dict["val_loss"], label="Val")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Model Loss")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("training_history.png")
    plt.close(fig)


def train_head(model, train_ds, val_ds, class_weights, epochs=EPOCHS):
    print(f"\nStage 1: training classification head for up to {epochs} epochs...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
    ]
    return model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )


def fine_tune(model, base_model, train_ds, val_ds, class_weights, epochs=FINE_TUNE_EPOCHS):
    print(f"\nStage 2: fine-tuning top MobileNetV2 layers for up to {epochs} epochs...")
    base_model.trainable = True
    for layer in base_model.layers[:-35]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7),
    ]
    return model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )


def evaluate_model(model, val_ds):
    loss, accuracy = model.evaluate(val_ds, verbose=0)
    print(f"\nValidation Accuracy: {accuracy * 100:.2f}%  |  Loss: {loss:.4f}")
    y_true, y_pred = [], []
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    from sklearn.metrics import classification_report, confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(NUM_CLASSES), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES), CLASSES)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Piece Classifier Confusion Matrix (val acc {accuracy * 100:.1f}%)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.close(fig)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=list(range(NUM_CLASSES)),
                                target_names=CLASSES, zero_division=0))
    return float(accuracy), float(loss)


def main():
    ap = argparse.ArgumentParser(description="Train chess piece classifier on piece_dataset")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--fine-tune-epochs", type=int, default=FINE_TUNE_EPOCHS)
    ap.add_argument("--no-fine-tune", action="store_true")
    args = ap.parse_args()

    if not DATA_DIR.exists():
        print(f"Dataset not found: {DATA_DIR}")
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds, class_weights, train_counts, val_counts = load_data()
    model, base_model = create_model()

    h1 = train_head(model, train_ds, val_ds, class_weights, epochs=args.epochs)
    hist = {k: list(v) for k, v in h1.history.items()}

    if not args.no_fine_tune and args.fine_tune_epochs > 0:
        h2 = fine_tune(model, base_model, train_ds, val_ds, class_weights, epochs=args.fine_tune_epochs)
        for k, v in h2.history.items():
            hist.setdefault(k, []).extend(v)

    plot_training_history(hist)
    acc, loss = evaluate_model(model, val_ds)

    keras_path = MODELS_DIR / "piece_classifier.keras"
    h5_path = MODELS_DIR / "piece_classifier.h5"
    meta_path = MODELS_DIR / "piece_classifier_meta.json"
    model.save(keras_path)
    model.save(h5_path)
    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "classes": CLASSES,
        "img_size": list(IMG_SIZE),
        "val_accuracy": round(acc, 4),
        "val_loss": round(loss, 4),
        "train_samples": sum(train_counts.values()),
        "val_samples": sum(val_counts.values()),
        "train_counts": train_counts,
        "val_counts": val_counts,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved {keras_path}, {h5_path}, and {meta_path}")


if __name__ == "__main__":
    main()
