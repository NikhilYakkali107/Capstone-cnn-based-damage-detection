import numpy as np, tensorflow as tf

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
d = interp.get_tensor_details()

# Layer 2 tensors (from the tensor list you printed earlier)
# tensor[16]: conv2d_1_2 output  [1,64,64,32]
# tensor[11]: conv2d_1_2 weights [32,3,3,16]  (TFLite: OC, KH, KW, IC)
# tensor[10]: conv2d_1_2 bias    [32]
# tensor[15]: max_pool_1 output  [1,64,64,16]  <-- Layer 2 input

w = interp.get_tensor(11).astype(np.int32)     # [OC][KH][KW][IC]
b = interp.get_tensor(10).astype(np.int64)     # [OC]
in_q  = d[15]['quantization_parameters']
out_q = d[16]['quantization_parameters']
in_scale  = in_q['scales'][0];   in_zp  = in_q['zero_points'][0]
out_scale = out_q['scales'][0];  out_zp = out_q['zero_points'][0]
w_scales  = d[11]['quantization_parameters']['scales']
w_zps     = d[11]['quantization_parameters']['zero_points']

print("in_scale, in_zp  :", in_scale, in_zp)
print("out_scale, out_zp:", out_scale, out_zp)
print("w_scales[:4]     :", w_scales[:4])
print("w_zps[:4]        :", w_zps[:4])
print("bias[:4]         :", b[:4])

# Transpose weights to [OC][IC][KH][KW] for our C array
w_t = np.transpose(w, (0, 3, 1, 2))
assert w_t.shape == (32, 16, 3, 3), w_t.shape

# Write weights header
with open('E:/Capstone/vitis/conv_layer_real/weights_layer2.h', 'w') as f:
    f.write("// Auto-generated: Layer 2 weights (conv2d_1_2), transposed to [OC][IC][KH][KW]\n")
    f.write("#ifndef WEIGHTS_LAYER2_H\n#define WEIGHTS_LAYER2_H\n\n")
    f.write("#define L2_OUT_CH 32\n#define L2_IN_CH 16\n#define L2_K 3\n\n")
    f.write("static const int layer2_weights[32][16][3][3] = {\n")
    for oc in range(32):
        f.write("  {\n")
        for ic in range(16):
            f.write("    {")
            for kh in range(3):
                f.write("{" + ",".join(str(int(x)) for x in w_t[oc,ic,kh,:]) + "}")
                if kh < 2: f.write(",")
            f.write("}")
            if ic < 15: f.write(",")
            f.write("\n")
        f.write("  }")
        if oc < 31: f.write(",")
        f.write("\n")
    f.write("};\n\n#endif\n")
print("Wrote weights_layer2.h")

# Compute per-channel Q31 multipliers (same formula that made Layer 1 pass)
M_int = []
for ch in range(32):
    real = (in_scale * w_scales[ch]) / out_scale
    m = int(round(real * (1 << 31)))
    if m >= (1 << 31): m -= (1 << 32)
    M_int.append(m)

with open('E:/Capstone/vitis/conv_layer_real/layer2_quant.h', 'w') as f:
    f.write("// Auto-generated: Layer 2 quant params\n")
    f.write("#ifndef LAYER2_QUANT_H\n#define LAYER2_QUANT_H\n\n")
    f.write(f"#define L2_IN_ZP   {int(in_zp)}\n")
    f.write(f"#define L2_OUT_ZP  {int(out_zp)}\n")
    f.write(f"#define L2_ACT_MIN {int(-128)}\n")
    f.write(f"#define L2_ACT_MAX {int(127)}\n")
    f.write(f"#define L2_PAD 1\n\n")
    f.write("static const int L2_BIAS[32] = {" + ",".join(str(int(x)) for x in b) + "};\n")
    f.write("static const int L2_MULT[32] = {" + ",".join(str(x) for x in M_int) + "};\n")
    f.write("\n#endif\n")
print("Wrote layer2_quant.h")
print("M_int =", M_int)