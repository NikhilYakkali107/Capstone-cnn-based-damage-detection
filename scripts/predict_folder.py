"""
predict_folder.py
-------------------
Runs your trained model on every image in a folder and tells you what each
one was classified as (crack / corrosion / spalling / no_damage), along
with the model's confidence.

Usage:
    python predict_folder.py --model models\four_class_cnn_model.keras --test_dir test

This does NOT require the images to be sorted into class subfolders --
unlike training, this just expects a flat folder of images you want
predictions for. Results are printed to the screen and also saved to a
CSV file so you have a record of every prediction.
"""

import argparse
import os
import csv

import numpy as np
import tensorflow as tf


def parse_args():
    parser = argparse.ArgumentParser(description="Classify every image in a folder using the trained CNN.")
    parser.add_argument("--model", type=str, required=True, help="Path to the trained .keras model file.")
    parser.add_argument("--test_dir", type=str, required=True, help="Folder containing images to classify.")
    parser.add_argument("--img_size", type=int, default=128, help="Must match the size used during training.")
    parser.add_argument("--output_csv", type=str, default="predictions.csv", help="Where to save results.")
    return parser.parse_args()


# These MUST be in the same order the model was trained with -- Keras
# assigns class indices alphabetically by folder name during training, so
# for a dataset with folders corrosion/ crack/ no_damage/ spalling/, the
# alphabetical order is exactly this list. If you trained with different
# folder names, update this list to match (alphabetical order of those names).
CLASS_NAMES = ["corrosion", "crack", "no_damage", "spalling"]


def load_and_preprocess_image(path, img_size):
    img = tf.keras.utils.load_img(path, target_size=(img_size, img_size))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = img_array / 255.0  # same normalization used during training
    return img_array


def main():
    args = parse_args()

    if not os.path.isdir(args.test_dir):
        raise FileNotFoundError(f"'{args.test_dir}' not found. Point --test_dir at your folder of test images.")

    print(f"Loading model from {args.model} ...")
    model = tf.keras.models.load_model(args.model)

    # Collect all image files in the folder (common extensions only)
    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")
    image_files = [f for f in sorted(os.listdir(args.test_dir)) if f.lower().endswith(valid_extensions)]

    if not image_files:
        raise RuntimeError(f"No image files found in '{args.test_dir}'.")

    print(f"Found {len(image_files)} image(s) to classify.\n")

    results = []

    for filename in image_files:
        path = os.path.join(args.test_dir, filename)
        img_array = load_and_preprocess_image(path, args.img_size)
        img_batch = np.expand_dims(img_array, axis=0)  # model expects a batch

        predictions = model.predict(img_batch, verbose=0)[0]

        if len(predictions) == 1:
            # Binary model (sigmoid output)
            confidence = float(predictions[0])
            predicted_class = "crack" if confidence > 0.5 else "no_damage"
            confidence_pct = confidence * 100 if predicted_class == "crack" else (1 - confidence) * 100
        else:
            # Multi-class model (softmax output)
            class_index = int(np.argmax(predictions))
            predicted_class = CLASS_NAMES[class_index]
            confidence_pct = float(predictions[class_index]) * 100

        print(f"{filename:40s} -> {predicted_class:12s} ({confidence_pct:.1f}% confidence)")
        results.append({"filename": filename, "predicted_class": predicted_class, "confidence_pct": f"{confidence_pct:.1f}"})

    # Save results to CSV for your records / report
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "predicted_class", "confidence_pct"])
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {args.output_csv}")

    # Quick summary count per class
    print("\nSummary:")
    for class_name in CLASS_NAMES:
        count = sum(1 for r in results if r["predicted_class"] == class_name)
        print(f"  {class_name:12s}: {count} image(s)")


if __name__ == "__main__":
    main()
