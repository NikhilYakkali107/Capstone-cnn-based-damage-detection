"""
train_crack_cnn.py
--------------------
A beginner-friendly, fully-working starter script to train a small CNN
for crack / no-crack image classification.

This is intentionally simple (not YOLO, not a huge pretrained backbone) so that:
  1) it's easy to understand line by line as you're learning, and
  2) the resulting model is small enough to later port to an FPGA.

Expected dataset layout (folder name = class label). Works for 2 classes
(binary crack/no-crack) OR any number of classes -- just add more folders:

    dataset/
        crack/
        spalling/
        corrosion/
        no_damage/

The script auto-detects however many class folders you provide and switches
between binary and multi-class output automatically. It also auto-computes
class weights so imbalanced datasets (e.g. far fewer corrosion photos than
crack photos) don't get ignored during training.

Usage:
    python train_crack_cnn.py --data_dir path/to/dataset --epochs 15
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, classification_report


def parse_args():
    parser = argparse.ArgumentParser(description="Train a small crack-detection CNN.")
    parser.add_argument("--data_dir", type=str, required=True,
                         help="Path to dataset folder containing one subfolder per class.")
    parser.add_argument("--img_size", type=int, default=128,
                         help="Images are resized to img_size x img_size before training.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--output_model", type=str, default="crack_cnn_model.keras")
    return parser.parse_args()


def compute_class_weights(data_dir, class_names):
    """
    Counts images per class folder and computes a weight for each class so that
    under-represented classes (e.g. you have far fewer corrosion photos than
    crack photos) get more "attention" during training instead of being ignored.

    Without this, a model trained on an imbalanced multi-class dataset often
    just learns to always predict the majority class and still looks like it
    has "good accuracy" -- class weighting is what prevents that.
    """
    counts = []
    for name in class_names:
        folder = os.path.join(data_dir, name)
        n = len([f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))])
        counts.append(n)

    total = sum(counts)
    num_classes = len(counts)
    weights = {i: total / (num_classes * c) for i, c in enumerate(counts)}

    print("\nClass counts and computed training weights:")
    for name, c, i in zip(class_names, counts, range(num_classes)):
        print(f"  {name:15s} count={c:6d}  weight={weights[i]:.3f}")

    return weights


def build_datasets(data_dir, img_size, batch_size):
    """
    Loads images directly from folders. Keras automatically:
      - assigns a label to each image based on its parent folder name
      - splits into train/validation sets (80/20 here)
      - resizes every image to (img_size, img_size)
    """
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(img_size, img_size),
        batch_size=batch_size,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(img_size, img_size),
        batch_size=batch_size,
    )

    class_names = train_ds.class_names  # e.g. ['Negative', 'Positive']
    print(f"Detected classes: {class_names}")

    # Normalize pixel values from [0,255] to [0,1] -- CNNs train much better this way.
    normalization_layer = layers.Rescaling(1.0 / 255)
    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

    # Speed up training by prefetching the next batch while the current one trains.
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)

    return train_ds, val_ds, class_names


# ---- OPTIONAL: data augmentation ----
# If you notice overfitting (see the beginner guide, Section 5), uncomment this
# block and insert it as the first layers of build_model() below.
#
# data_augmentation = tf.keras.Sequential([
#     layers.RandomFlip("horizontal_and_vertical"),
#     layers.RandomRotation(0.1),
#     layers.RandomZoom(0.1),
# ])


def build_model(img_size, num_classes):
    """
    A small CNN: 3 convolution blocks, each shrinking the image while
    increasing the number of learned filters, followed by a small
    fully-connected classification head.

    This is deliberately NOT YOLO and NOT a huge pretrained backbone --
    small on purpose, so it's easy to understand and, later, easy to
    port to an FPGA (fewer layers/parameters = fewer resources needed).
    """
    inputs = tf.keras.Input(shape=(img_size, img_size, 3))

    # -- Conv block 1 --
    x = layers.Conv2D(16, kernel_size=3, activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D()(x)

    # -- Conv block 2 --
    x = layers.Conv2D(32, kernel_size=3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)

    # -- Conv block 3 --
    x = layers.Conv2D(64, kernel_size=3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)

    # -- Classification head --
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)  # randomly "turns off" neurons during training to reduce overfitting

    if num_classes == 2:
        # Binary classification: one output neuron, sigmoid gives a 0-1 "crack probability"
        outputs = layers.Dense(1, activation="sigmoid")(x)
        loss_fn = "binary_crossentropy"
    else:
        # Multi-class (e.g. crack / spalling / corrosion / no_damage):
        # uncomment this branch's usage once you expand beyond 2 folders/classes.
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        loss_fn = "sparse_categorical_crossentropy"

    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss=loss_fn, metrics=["accuracy"])
    return model


def plot_history(history, out_path="training_curves.png"):
    """Saves a plot of accuracy and loss over training so you can see if it's learning well."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(history.history["accuracy"], label="train acc")
    axes[0].plot(history.history["val_accuracy"], label="val acc")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train loss")
    axes[1].plot(history.history["val_loss"], label="val loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path)
    print(f"Saved training curves to {out_path}")


def evaluate_model(model, val_ds, class_names):
    """Prints a confusion matrix and per-class precision/recall so you know WHERE it's making mistakes."""
    y_true = []
    y_pred = []

    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        if preds.shape[-1] == 1:
            pred_labels = (preds > 0.5).astype(int).flatten()
        else:
            pred_labels = np.argmax(preds, axis=1)
        y_true.extend(labels.numpy())
        y_pred.extend(pred_labels)

    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(class_names)
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))


def main():
    args = parse_args()

    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(
            f"'{args.data_dir}' not found. Point --data_dir at your dataset folder "
            f"(it should contain one subfolder per class, e.g. Positive/ and Negative/)."
        )

    train_ds, val_ds, class_names = build_datasets(args.data_dir, args.img_size, args.batch_size)
    model = build_model(args.img_size, num_classes=len(class_names))
    model.summary()

    class_weights = compute_class_weights(args.data_dir, class_names)

    print(f"\nStarting training for {args.epochs} epochs...\n")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
    )

    model.save(args.output_model)
    print(f"\nModel saved to {args.output_model}")

    plot_history(history)
    evaluate_model(model, val_ds, class_names)


if __name__ == "__main__":
    main()
