import numpy as np, tensorflow as tf

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
d = interp.get_tensor_details()

# Layer 1 details
print("Input[0]  :", d[0]['name'], d[0]['shape'], "quant:", interp.get_input_details()[0]['quantization'])
print("W[13]     :", d[13]['shape'], "quant_scales(len):", len(d[13]['quantization_parameters']['scales']),
      "first 3 scales:", d[13]['quantization_parameters']['scales'][:3], "zps:", d[13]['quantization_parameters']['zero_points'][:3])
print("B[12]     :", d[12]['shape'], "quant:", d[12]['quantization_parameters'])
print("Out[14]   :", d[14]['shape'], "quant:", d[14]['quantization_parameters'])

# Get real per-channel scales from tflite (not the header's derived ones)
w_scales = d[13]['quantization_parameters']['scales']
w_zps    = d[13]['quantization_parameters']['zero_points']
in_q  = interp.get_input_details()[0]['quantization']       # (scale, zp)
out_q = d[14]['quantization_parameters']                    # dict
print("\nin_scale, in_zp =", in_q)
print("out_scale, out_zp =", out_q['scales'][0], out_q['zero_points'][0])

# Compute real multiplier per channel
in_scale = in_q[0]
out_scale = out_q['scales'][0]
print("\nPer-channel real multipliers:")
for ch in range(16):
    real = (in_scale * w_scales[ch]) / out_scale
    print(f"  ch{ch:02d}: w_scale={w_scales[ch]:.10f}  real_M={real:.10f}")

# What does the header say?
print("\nHeader M/2^31 for first 3 (should equal real_M above):")
hdr_M = [1954277821, 2021757390, 1402607720]
for ch in range(3):
    print(f"  ch{ch}: {hdr_M[ch]/2**31:.10f}")

# Bias-only: all input = -128 (zero after subtracting in_zp = 0), so acc = 0
# out = ((0 + bias) * real_M) + out_zp, clamped to [-128,127]
print("\nBias-only prediction (input all = -128, so acc=0):")
for ch in range(4):
    real = (in_scale * w_scales[ch]) / out_scale
    v = int(interp.get_tensor(12)[ch])
    pred = round(v * real) + out_q['zero_points'][0]
    print(f"  ch{ch}: bias={v}, pred_out={pred}, clamp={max(-128,min(127,pred))}")

# Compare to what the model actually produces for all-zero input
inp = np.full((1,128,128,3), -128, dtype=np.int8)
interp.set_tensor(interp.get_input_details()[0]['index'], inp)
interp.invoke()
# We can't read tensor 14 through API, but full output tells us nothing about layer 1.
# So instead: use tflite's per-tensor output if available... it isn't. Just print ops info.
print("\nOps info:")
for o in interp._get_ops_details()[:2]:
    print("  ", o['op_name'], o['inputs'].tolist(), "->", o['outputs'].tolist())