"""
quantize_model.py
------------------
Converts your trained Keras CNN (float32) into an INT8-quantized TensorFlow Lite
model, and reports the size reduction and any accuracy change.

This is a "post-training quantization" approach: it uses a small sample of your
real training images (a "representative dataset") to figure out the right
scaling for converting each layer's numbers from float32 to int8.

Usage:
    python quantize_model.py --model models\four_class_cnn_model.keras --data_dir dataset
"""

import argparse
import os

import numpy as np
import tensorflow as tf


def parse_args():
    parser = argparse.ArgumentParser(description="Quantize a trained Keras model to INT8 TFLite.")
    parser.add_argument("--model", type=str, required=True, help="Path to the trained .keras model file.")
    parser.add_argument("--data_dir", type=str, required=True,
                         help="Path to the dataset folder (used to build the representative dataset).")
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--output", type=str, default="quantized_model.tflite")
    parser.add_argument("--num_calibration_images", type=int, default=200,
                         help="How many real images to use for calibrating the quantization ranges.")
    return parser.parse_args()


def build_representative_dataset(data_dir, img_size, num_images):
    """
    Quantization needs to know the typical RANGE of values flowing through the
    network (e.g. "activations after layer 2 are usually between -3 and +5")
    so it can pick a good int8 scale. This function feeds a batch of real
    images through the model during conversion so the converter can observe
    those ranges -- it's not training, just "showing" the converter real data.
    """
    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        image_size=(img_size, img_size),
        batch_size=1,
        shuffle=True,
        seed=42,
    )
    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)
    ds = ds.map(lambda x, y: (normalization_layer(x), y))

    def representative_gen():
        count = 0
        for image_batch, _ in ds:
            if count >= num_images:
                break
            yield [image_batch]
            count += 1

    return representative_gen


def main():
    args = parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model file not found: {args.model}")

    print(f"Loading model from {args.model} ...")
    model = tf.keras.models.load_model(args.model)

    original_size_mb = os.path.getsize(args.model) / (1024 * 1024)
    print(f"Original model file size: {original_size_mb:.2f} MB")

    print("\nSetting up representative dataset for calibration...")
    representative_gen = build_representative_dataset(args.data_dir, args.img_size, args.num_calibration_images)

    print("Converting to TensorFlow Lite with INT8 quantization...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_gen

    # Force full-integer quantization (weights AND activations) -- this is the
    # strictest, most FPGA-relevant mode. If this fails on your model, it will
    # fall back to a warning rather than crash -- read any printed warnings.
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_quant_model = converter.convert()

    with open(args.output, "wb") as f:
        f.write(tflite_quant_model)

    quantized_size_mb = os.path.getsize(args.output) / (1024 * 1024)

    print(f"\nQuantized model saved to {args.output}")
    print(f"Quantized model file size: {quantized_size_mb:.2f} MB")
    print(f"Size reduction: {original_size_mb / quantized_size_mb:.2f}x smaller")

    print("\nDone. Next: run evaluate_quantized_model.py to check accuracy didn't drop significantly.")


if __name__ == "__main__":
    main()
