"""
evaluate_quantized_model.py
-----------------------------
Runs the INT8-quantized TFLite model against your validation data and reports
accuracy + a confusion matrix -- exactly like evaluate_model() did for your
original Keras model, so you can directly compare "before quantization" vs
"after quantization" and confirm you didn't lose meaningful accuracy.

Usage:
    python evaluate_quantized_model.py --tflite_model quantized_model.tflite --data_dir dataset
"""

import argparse
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a quantized TFLite model.")
    parser.add_argument("--tflite_model", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--img_size", type=int, default=128)
    return parser.parse_args()


def main():
    args = parse_args()

    # Load validation split the same way training did (same seed = same split)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(args.img_size, args.img_size),
        batch_size=1,
    )
    class_names = val_ds.class_names
    print(f"Classes: {class_names}")

    interpreter = tf.lite.Interpreter(model_path=args.tflite_model)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_scale, input_zero_point = input_details["quantization"]

    y_true = []
    y_pred = []

    print("Running inference on validation set (this may take a while on CPU)...")
    for i, (image, label) in enumerate(val_ds):
        img = image.numpy() / 255.0  # normalize same as training

        # Quantize the input image to int8 using the model's own scale/zero-point
        img_int8 = (img / input_scale + input_zero_point).astype(np.int8)

        interpreter.set_tensor(input_details["index"], img_int8)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details["index"])

        if output.shape[-1] == 1:
            pred = int(output[0][0] > 0)
        else:
            pred = int(np.argmax(output[0]))

        y_true.append(int(label.numpy()[0]))
        y_pred.append(pred)

        if (i + 1) % 500 == 0:
            print(f"  ...{i + 1} images evaluated")

    print("\nQuantized Model - Confusion Matrix (rows=actual, cols=predicted):")
    print(class_names)
    print(confusion_matrix(y_true, y_pred))

    print("\nQuantized Model - Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))


if __name__ == "__main__":
    main()
