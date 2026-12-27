import numpy as np, tensorflow as tf

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()

inp_chw = np.loadtxt('E:/Capstone/golden/golden_input.txt', dtype=int).reshape(3, 128, 128)
inp_nhwc = np.transpose(inp_chw, (1, 2, 0)).reshape(1, 128, 128, 3).astype(np.int8)

interp.set_tensor(interp.get_input_details()[0]['index'], inp_nhwc)
interp.invoke()

logits = interp.get_tensor(26) 
print("Final logits:", logits.flatten().tolist())
np.savetxt('E:/Capstone/golden/dense_output.txt', logits.flatten(), fmt='%d')

flat = interp.get_tensor(23)
print("Flatten input range:", flat.min(), flat.max())
np.savetxt('E:/Capstone/golden/dense_input.txt', flat.flatten(), fmt='%d')