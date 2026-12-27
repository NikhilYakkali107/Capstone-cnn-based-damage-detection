import numpy as np, tensorflow as tf

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
d = interp.get_tensor_details()

w1 = interp.get_tensor(7).astype(np.int32)
b1 = interp.get_tensor(6).astype(np.int32)
w2 = interp.get_tensor(5).astype(np.int32)
b2 = interp.get_tensor(4).astype(np.int32)
flat = np.loadtxt('E:/Capstone/golden/dense_input.txt', dtype=int).astype(np.int32)

in1_zp = d[23]['quantization_parameters']['zero_points'][0]
out1_zp = d[24]['quantization_parameters']['zero_points'][0]
in1_s = d[23]['quantization_parameters']['scales'][0]
out1_s = d[24]['quantization_parameters']['scales'][0]

s = np.dot((flat - in1_zp), w1.T) + b1
M1 = np.array([int(round(((in1_s * ws) / out1_s) * (1 << 31))) for ws in d[7]['quantization_parameters']['scales']])

prod1 = np.zeros(64, dtype=np.int32)
for j in range(64):
    v = s[j]
    if v >= 0:
        prod1[j] = (v * M1[j] + (1 << 30)) >> 31
    else:
        prod1[j] = -(((-v) * M1[j] + (1 << 30)) >> 31)

d1_u8 = prod1 + 128
d1_u8 = np.clip(d1_u8, 0, 255)
d1_int8 = d1_u8 - 128

print("Dense 1 out (int8):", d1_int8[:10].tolist())

in2_zp = d[24]['quantization_parameters']['zero_points'][0]
out2_zp = d[25]['quantization_parameters']['zero_points'][0]
in2_s = d[24]['quantization_parameters']['scales'][0]
out2_s = d[25]['quantization_parameters']['scales'][0]

s2 = np.dot((d1_int8 - in2_zp), w2.T) + b2
M2 = np.array([int(round(((in2_s * ws) / out2_s) * (1 << 31))) for ws in d[5]['quantization_parameters']['scales']])

prod2 = np.zeros(4, dtype=np.int32)
for j in range(4):
    v = s2[j]
    if v >= 0:
        prod2[j] = (v * M2[j] + (1 << 30)) >> 31
    else:
        prod2[j] = -(((-v) * M2[j] + (1 << 30)) >> 31)

o2_u8 = np.clip(prod2 + 48, 0, 255)
o2_int8 = o2_u8 - 128

print("Dense 2 out (int8):", o2_int8.tolist())
print("Dense 2 out (uint8):", o2_u8.tolist())
print("TFLite expected final: [-128, 127, -128, -128]")