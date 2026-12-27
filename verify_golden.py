import numpy as np
import tensorflow as tf

# Load golden files
inp = np.loadtxt('E:/Capstone/golden/golden_input.txt', dtype=int).reshape(3, 128, 128)  # CHW
out_gold = np.loadtxt('E:/Capstone/golden/golden_output.txt', dtype=int).reshape(16, 128, 128)  # CHW

# Convert CHW -> NHWC for TFLite
inp_nhwc = np.transpose(inp, (1, 2, 0)).reshape(1, 128, 128, 3).astype(np.int8)

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()

# Get input/output details
inp_det = interp.get_input_details()[0]
print("Model input:", inp_det['name'], inp_det['shape'], inp_det['dtype'])
out_det = interp.get_output_details()[0]
print("Model output:", out_det['name'], out_det['shape'], out_det['dtype'])

# Set input
interp.set_tensor(inp_det['index'], inp_nhwc)
interp.invoke()

# Get output (should be full model output, not just layer 1)
full_out = interp.get_tensor(out_det['index'])
print("Full model output shape:", full_out.shape)

# That's the FINAL output, not layer 1. We need layer 1 intermediate.
# Find the conv2d output tensor
details = interp.get_tensor_details()
for d in details:
    print(f"  tensor[{d['index']}]: {d['name']}, shape={d['shape']}, dtype={d['dtype']}")