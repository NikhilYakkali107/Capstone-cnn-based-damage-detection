import numpy as np, tensorflow as tf, os

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
d = interp.get_tensor_details()

# Helper to requantize
def requant(v, M):
    v = int(v); M = int(M)
    if v >= 0:
        return (v * M + (1 << 30)) >> 31
    else:
        return -(((-v) * M + (1 << 30)) >> 31)

# 1. Load golden input (CHW)
inp_chw = np.loadtxt('E:/Capstone/golden/golden_input.txt', dtype=int).reshape(3, 128, 128)
inp_nhwc = np.transpose(inp_chw, (1, 2, 0)).astype(np.int64)

# --- Recompute Layer 1 ---
w1 = interp.get_tensor(13).astype(np.int64)
b1 = interp.get_tensor(12).astype(np.int64)
in1_q  = interp.get_input_details()[0]['quantization']
out1_q = d[14]['quantization_parameters']
in1_s, in1_zp = in1_q[0], in1_q[1]
out1_s, out1_zp = out1_q['scales'][0], out1_q['zero_points'][0]
w1_scales = d[13]['quantization_parameters']['scales']
M1 = [int(round(((in1_s * w1_scales[ch]) / out1_s) * (1 << 31))) for ch in range(16)]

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
            layer1_out[oh, ow, oc] = max(-128, min(127, requant(s + int(b1[oc]), M1[oc]) + out1_zp))

# --- MaxPool 1 ---
pool1 = np.zeros((64, 64, 16), dtype=np.int64)
for c in range(16):
    for oh in range(64):
        for ow in range(64):
            pool1[oh, ow, c] = int(layer1_out[oh*2:oh*2+2, ow*2:ow*2+2, c].max())

# --- Recompute Layer 2 ---
w2 = interp.get_tensor(11).astype(np.int64)
b2 = interp.get_tensor(10).astype(np.int64)
in2_q  = d[15]['quantization_parameters']
out2_q = d[16]['quantization_parameters']
in2_s, in2_zp = in2_q['scales'][0], in2_q['zero_points'][0]
out2_s, out2_zp = out2_q['scales'][0], out2_q['zero_points'][0]
w2_scales = d[11]['quantization_parameters']['scales']
M2 = [int(round(((in2_s * w2_scales[ch]) / out2_s) * (1 << 31))) for ch in range(32)]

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
            layer2_out[oh, ow, oc] = max(-128, min(127, requant(s + int(b2[oc]), M2[oc]) + out2_zp))

# --- MaxPool 2 (Layer 3 Input) ---
pool2 = np.zeros((32, 32, 32), dtype=np.int64)
for c in range(32):
    for oh in range(32):
        for ow in range(32):
            pool2[oh, ow, c] = int(layer2_out[oh*2:oh*2+2, ow*2:ow*2+2, c].max())
print("Pool2 (Layer3 input) range:", pool2.min(), pool2.max())

# --- Recompute Layer 3 ---
w3 = interp.get_tensor(9).astype(np.int64)
b3 = interp.get_tensor(8).astype(np.int64)
in3_q  = d[17]['quantization_parameters']
out3_q = d[18]['quantization_parameters']
in3_s, in3_zp = in3_q['scales'][0], in3_q['zero_points'][0]
out3_s, out3_zp = out3_q['scales'][0], out3_q['zero_points'][0]
w3_scales = d[9]['quantization_parameters']['scales']
M3 = [int(round(((in3_s * w3_scales[ch]) / out3_s) * (1 << 31))) for ch in range(64)]

layer3_out = np.zeros((32, 32, 64), dtype=np.int64)
for oc in range(64):
    for oh in range(32):
        for ow in range(32):
            s = 0
            for ic in range(32):
                for kr in range(3):
                    for kc in range(3):
                        ih, iw = oh+kr-1, ow+kc-1
                        x = int(pool2[ih, iw, ic]) if (0<=ih<32 and 0<=iw<32) else in3_zp
                        s += (x - in3_zp) * int(w3[oc, kr, kc, ic])
            layer3_out[oh, ow, oc] = max(-128, min(127, requant(s + int(b3[oc]), M3[oc]) + out3_zp))

print("Layer 3 recomputed, range:", layer3_out.min(), layer3_out.max())

# Save as CHW
pool2_chw   = np.transpose(pool2, (2, 0, 1))      # [32, 32, 32]
layer3_chw  = np.transpose(layer3_out, (2, 0, 1)) # [64, 32, 32]

np.savetxt('E:/Capstone/golden/layer3_input.txt',  pool2_chw.flatten(),  fmt='%d')
np.savetxt('E:/Capstone/golden/layer3_output.txt', layer3_chw.flatten(), fmt='%d')
print("Wrote layer3_input.txt  shape:", pool2_chw.shape)
print("Wrote layer3_output.txt shape:", layer3_chw.shape)