import numpy as np, tensorflow as tf

# --- load golden input (assume CHW, we verified it doesn't matter for mismatch count) ---
inp_chw = np.loadtxt('E:/Capstone/golden/golden_input.txt', dtype=int).reshape(3,128,128)
inp_nhwc = np.transpose(inp_chw, (1,2,0)).reshape(1,128,128,3).astype(np.int8)

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
interp.set_tensor(interp.get_input_details()[0]['index'], inp_nhwc)
interp.invoke()

d = interp.get_tensor_details()
w = interp.get_tensor(13).astype(np.int32)           # [16][3][3][3]
b = interp.get_tensor(12).astype(np.int32)           # [16]
w_scales = d[13]['quantization_parameters']['scales']
in_scale = interp.get_input_details()[0]['quantization'][0]
in_zp    = interp.get_input_details()[0]['quantization'][1]
out_scale = d[14]['quantization_parameters']['scales'][0]
out_zp    = d[14]['quantization_parameters']['zero_points'][0]

# --- compute layer 1 output with TFLite-exact rounding ---
out = np.zeros((128,128,16), dtype=np.int32)
for oc in range(16):
    real_M = (in_scale * w_scales[oc]) / out_scale
    # find (M_int, shift) s.t. M_int ≈ real_M * 2^31 and shift=0 (i.e. 1 fixed-point Q31 multiply)
    M_int = int(round(real_M * (1 << 31)))
    if M_int >= (1 << 31): M_int -= (1 << 32)
    for oh in range(128):
        for ow in range(128):
            s = 0
            for ic in range(3):
                for kr in range(3):
                    for kc in range(3):
                        ih = oh + kr - 1; iw = ow + kc - 1
                        x = int(inp_nhwc[0,ih,iw,ic]) if (0<=ih<128 and 0<=iw<128) else in_zp
                        s += (x - in_zp) * int(w[oc,kr,kc,ic])
            v = s + int(b[oc])
            # TFLite rounding: round-half-away-from-zero
            if v >= 0:
                prod = (v * M_int + (1 << 30)) >> 31
            else:
                prod = -(((-v) * M_int + (1 << 30)) >> 31)
            o = prod + out_zp
            o = max(-128, min(127, o))
            out[oh,ow,oc] = o

# Save as CHW (transpose from NHWC to CHW)
out_chw = np.transpose(out, (2,0,1))
np.savetxt('E:/Capstone/golden/golden_output_FIXED.txt', out_chw.flatten(), fmt='%d')
print("Wrote golden_output_FIXED.txt, shape:", out_chw.shape, "range:", out_chw.min(), out_chw.max())

# Quick sanity vs old golden
old = np.loadtxt('E:/Capstone/golden/golden_output.txt', dtype=int).reshape(16,128,128)
diff = np.abs(old - out_chw)
print("vs old golden: mismatches=", int(np.sum(diff>0)), "maxdiff=", int(diff.max()))