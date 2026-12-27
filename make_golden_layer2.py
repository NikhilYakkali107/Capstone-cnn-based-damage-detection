import numpy as np, tensorflow as tf, os

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
d = interp.get_tensor_details()

# 1. Load the golden input (CHW)
inp_chw = np.loadtxt('E:/Capstone/golden/golden_input.txt', dtype=int).reshape(3, 128, 128)
inp_nhwc = np.transpose(inp_chw, (1, 2, 0)).astype(np.int64)   # use int64 throughout

# 2. Recompute Layer 1 output (tensor 14)
w1 = interp.get_tensor(13).astype(np.int64)
b1 = interp.get_tensor(12).astype(np.int64)
w1_scales = d[13]['quantization_parameters']['scales']
in1_q  = interp.get_input_details()[0]['quantization']
out1_q = d[14]['quantization_parameters']
in1_scale, in1_zp = in1_q[0], in1_q[1]
out1_scale, out1_zp = out1_q['scales'][0], out1_q['zero_points'][0]

M1 = []
for ch in range(16):
    real = (in1_scale * w1_scales[ch]) / out1_scale
    m = int(round(real * (1 << 31)))
    if m >= (1 << 31): m -= (1 << 32)
    M1.append(m)

def requant(v, M):
    v = int(v); M = int(M)
    if v >= 0:
        return (v * M + (1 << 30)) >> 31
    else:
        return -(((-v) * M + (1 << 30)) >> 31)

layer1_out = np.zeros((128, 128, 16), dtype=np.int64)
for oc in range(16):
    for oh in range(128):
        for ow in range(128):
            s = 0
            for ic in range(3):
                for kr in range(3):
                    for kc in range(3):
                        ih, iw = oh+kr-1, ow+kc-1
                        x = int(inp_nhwc[ih, iw, ic]) if (0<=ih<128 and 0<=iw<128) else in1_zp
                        s += (x - in1_zp) * int(w1[oc, kr, kc, ic])
            v = s + int(b1[oc])
            o = requant(v, M1[oc]) + out1_zp
            layer1_out[oh, ow, oc] = max(-128, min(127, o))

print("Layer 1 recomputed, range:", layer1_out.min(), layer1_out.max())

# 3. MaxPool 2x2 stride 2
pool1 = np.zeros((64, 64, 16), dtype=np.int64)
for c in range(16):
    for oh in range(64):
        for ow in range(64):
            win = layer1_out[oh*2:oh*2+2, ow*2:ow*2+2, c]
            pool1[oh, ow, c] = int(win.max())
print("Pool1 (Layer2 input) range:", pool1.min(), pool1.max())

# 4. Recompute Layer 2 output (tensor 16)
w2 = interp.get_tensor(11).astype(np.int64)
b2 = interp.get_tensor(10).astype(np.int64)
w2_scales = d[11]['quantization_parameters']['scales']
in2_q  = d[15]['quantization_parameters']
out2_q = d[16]['quantization_parameters']
in2_scale, in2_zp = in2_q['scales'][0], in2_q['zero_points'][0]
out2_scale, out2_zp = out2_q['scales'][0], out2_q['zero_points'][0]

M2 = []
for ch in range(32):
    real = (in2_scale * w2_scales[ch]) / out2_scale
    m = int(round(real * (1 << 31)))
    if m >= (1 << 31): m -= (1 << 32)
    M2.append(m)

layer2_out = np.zeros((64, 64, 32), dtype=np.int64)
for oc in range(32):
    for oh in range(64):
        for ow in range(64):
            s = 0
            for ic in range(16):
                for kr in range(3):
                    for kc in range(3):
                        ih, iw = oh+kr-1, ow+kc-1
                        x = int(pool1[ih, iw, ic]) if (0<=ih<64 and 0<=iw<64) else in2_zp
                        s += (x - in2_zp) * int(w2[oc, kr, kc, ic])
            v = s + int(b2[oc])
            o = requant(v, M2[oc]) + out2_zp
            layer2_out[oh, ow, oc] = max(-128, min(127, o))

print("Layer 2 recomputed, range:", layer2_out.min(), layer2_out.max())

# 5. Save as CHW
pool1_chw   = np.transpose(pool1,      (2, 0, 1))
layer2_chw  = np.transpose(layer2_out,(2, 0, 1))

np.savetxt('E:/Capstone/golden/layer2_input.txt',  pool1_chw.flatten(),  fmt='%d')
np.savetxt('E:/Capstone/golden/layer2_output.txt', layer2_chw.flatten(), fmt='%d')
print("Wrote layer2_input.txt  shape:", pool1_chw.shape)
print("Wrote layer2_output.txt shape:", layer2_chw.shape)
print("Sample pool1_chw[0..2][0][0]:", pool1_chw[0:3, 0, 0].tolist())
print("Sample layer2_chw[0..3][0][0]:", layer2_chw[0:4, 0, 0].tolist())