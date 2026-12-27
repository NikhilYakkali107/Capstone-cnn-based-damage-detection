import numpy as np, tensorflow as tf

# Load the exact same input our C code uses
flat = np.loadtxt('E:/Capstone/golden/dense_input.txt', dtype=int).astype(np.int8)

# Load the TFLite model
interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()

# The input to the dense layer is the flatten tensor (shape 1x16384)
# We can't set intermediate tensors, so we'll run the full model on the image
inp_chw = np.loadtxt('E:/Capstone/golden/golden_input.txt', dtype=int).reshape(3,128,128)
inp_nhwc = np.transpose(inp_chw, (1,2,0)).reshape(1,128,128,3).astype(np.int8)
interp.set_tensor(interp.get_input_details()[0]['index'], inp_nhwc)
interp.invoke()

# Get the final logits
logits = interp.get_tensor(26) # StatefulPartitionedCall_1:0

# Print the classes as they are in the model
print("TFLite full model logits:", logits.flatten().tolist())
np.savetxt('E:/Capstone/golden/dense_output_fixed.txt', logits.flatten(), fmt='%d')
print("Wrote dense_output_fixed.txt")

# Also, let's run the dense layer manually with the exact same weights and input
w1 = interp.get_tensor(7).astype(np.int32)
b1 = interp.get_tensor(6).astype(np.int32)
d = interp.get_tensor_details()
in_zp = d[23]['quantization_parameters']['zero_points'][0]
out_zp = d[24]['quantization_parameters']['zero_points'][0]

# Manual dense 1 (using our exact input)
s = np.dot((flat.astype(np.int32) - in_zp), w1.T) + b1  # shape (64,)
print("Manual Dense 1 (v):", s[:4].tolist())

# Note: The manual output for class 2 should be positive, class 1 negative (or vice versa)
# We will just write the TFLite output to the golden file