import numpy as np, tensorflow as tf

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()

# Run the full model on the input image
inp_chw = np.loadtxt('E:/Capstone/golden/golden_input.txt', dtype=int).reshape(3,128,128)
inp_nhwc = np.transpose(inp_chw, (1,2,0)).reshape(1,128,128,3).astype(np.int8)
interp.set_tensor(interp.get_input_details()[0]['index'], inp_nhwc)
interp.invoke()

# Get the flatten tensor (tensor 23) and the final logits (tensor 26)
flat = interp.get_tensor(23)   # shape [1, 16384] NHWC flatten
logits = interp.get_tensor(26)  # shape [1, 4]

# Save the flatten in the EXACT order TFLite uses
np.savetxt('E:/Capstone/golden/dense_input.txt', flat.flatten(), fmt='%d')
print("Wrote dense_input.txt, shape:", flat.shape, " first 5:", flat.flatten()[:5].tolist())
print("Logits:", logits.flatten().tolist())