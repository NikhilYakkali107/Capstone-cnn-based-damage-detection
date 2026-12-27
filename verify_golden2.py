import numpy as np, tensorflow as tf

# Load golden
inp_chw = np.loadtxt('E:/Capstone/golden/golden_input.txt', dtype=int).reshape(3,128,128)
out_gold = np.loadtxt('E:/Capstone/golden/golden_output.txt', dtype=int).reshape(16,128,128)

# Build NHWC input
inp_nhwc = np.transpose(inp_chw, (1,2,0)).reshape(1,128,128,3).astype(np.int8)

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
interp.set_tensor(interp.get_input_details()[0]['index'], inp_nhwc)

# We need intermediate tensor 14. Run all ops up to tensor 14 manually.
# Easiest: run full model then use a trick — re-run with output = tensor 14.
try:
    # Get ops
    ops = interp._get_ops_details()
    print("ops:", [(o['op_name'], o['inputs'].tolist(), o['outputs'].tolist()) for o in ops[:6]])
except Exception as e:
    print("ops fail:", e)

interp.invoke()

# TFLite doesn't expose intermediates through public API.
# So recompute layer 1 by hand with tensor 13 weights, 12 bias, 14 scale.
w_t = interp.get_tensor(13)      # [OC][KH][KW][IC] = [16][3][3][3]
b_t = interp.get_tensor(12)      # [16]
print("w shape:", w_t.shape, "b shape:", b_t.shape)
print("tflite w[0,0,0,:] =", w_t[0,0,0,:].tolist())
print("tflite w[0,1,0,:] =", w_t[0,1,0,:].tolist())

# Compare to header values
hdr_w000 = [-127, -7, -29]   # header[oc=0][ic=0][kh=0][kw=0..2]
hdr_w100 = [33, 62, 99]      # header[oc=0][ic=1][kh=0][kw=0..2]
hdr_w200 = [-78, -5, 109]    # header[oc=0][ic=2][kh=0][kw=0..2]
print("hdr w[oc=0][ic=0][kh=0][kw=0..2] =", hdr_w000)
print("hdr w[oc=0][ic=1][kh=0][kw=0..2] =", hdr_w100)
print("hdr w[oc=0][ic=2][kh=0][kw=0..2] =", hdr_w200)

# Check both interpretations of the header:
# (a) header[oc][ic][kh][kw] == tflite[oc][kh][kw][ic] → transposed wrongly? Or right?
# TFLite [0,0,0,:] = all IC at (oc=0, kh=0, kw=0)
# Header [0,:,0,0] = all IC at (oc=0, kh=0, kw=0)  -> list all 3 ICs
print("hdr [oc=0, kh=0, kw=0, ic=0..2] =", [(-127), (33), (-78)])  # from file
print("tflite[0,0,0,:] =", w_t[0,0,0,:].tolist())
print("MATCH if tflite[0,0,0,:] == [-127, 33, -78]")

# Also check: tflite[0,0,1,:] (kh=0, kw=1, all ic) vs header[0,:,0,1]
print("tflite[0,0,1,:] =", w_t[0,0,1,:].tolist())
print("hdr [oc=0, ic=*, kh=0, kw=1] = [(-7), (62), (-5)]")