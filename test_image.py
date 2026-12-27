import sys
import numpy as np
from PIL import Image
import tensorflow as tf

img_path = sys.argv[1]
print(f"Loading image: {img_path}")

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="models/fixed_quantized_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Load and preprocess image
img = Image.open(img_path).convert('RGB').resize((128, 128))
img_data = np.array(img, dtype=np.float32)
img_data = (img_data / 127.5) - 1.0
img_data = np.expand_dims(img_data, axis=0)

# Check if model expects INT8 or FLOAT32
input_type = input_details[0]['dtype']

if input_type == np.int8:
    print("Model expects INT8. Quantizing input...")
    scale, zero_point = input_details[0]['quantization']
    img_data = (img_data / scale + zero_point).astype(np.int8)
else:
    print("Model expects FLOAT32. Feeding raw float...")
    img_data = img_data.astype(np.float32)

# Run inference
interpreter.set_tensor(input_details[0]['index'], img_data)
interpreter.invoke()
output_data = interpreter.get_tensor(output_details[0]['index'])

# Dequantize output if necessary
if output_details[0]['dtype'] == np.int8:
    out_scale, out_zp = output_details[0]['quantization']
    output_data = (output_data.astype(np.float32) - out_zp) * out_scale

classes = ['corrosion', 'crack', 'no_damage', 'spalling']
prediction = classes[np.argmax(output_data)]
confidence = np.max(output_data) * 100
print(f"Result: {prediction} ({confidence:.2f}%)")