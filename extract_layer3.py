import numpy as np, tensorflow as tf

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
d = interp.get_tensor_details()

# Layer 3 tensors
# tensor[18]: conv2d_2_1 output  [1,32,32,64]
# tensor[9] : conv2d_2_1 weights [64,3,3,32]  (TFLite: OC, KH, KW, IC)
# tensor[8] : conv2d_2_1 bias    [64]
# tensor[17]: max_pooling2d_1_2  [1,32,32,32] (Layer 3 input)

w = interp.get_tensor(9).astype(np.int32)      # [OC][KH][KW][IC]
b = interp.get_tensor(8).astype(np.int64)      # [OC]
in_q  = d[17]['quantization_parameters']
out_q = d[18]['quantization_parameters']
in_scale, in_zp = in_q['scales'][0], in_q['zero_points'][0]
out_scale, out_zp = out_q['scales'][0], out_q['zero_points'][0]
w_scales = d[9]['quantization_parameters']['scales']

print("in_scale, in_zp  :", in_scale, in_zp)
print("out_scale, out_zp:", out_scale, out_zp)

# Transpose weights to [OC][IC][KH][KW]
w_t = np.transpose(w, (0, 3, 1, 2))
assert w_t.shape == (64, 32, 3, 3), w_t.shape

# Write weights header
with open('E:/Capstone/vitis/conv_layer_real/weights_layer3.h', 'w') as f:
    f.write("// Auto-generated: Layer 3 weights (conv2d_2_1), transposed to [OC][IC][KH][KW]\n")
    f.write("#ifndef WEIGHTS_LAYER3_H\n#define WEIGHTS_LAYER3_H\n\n")
    f.write("#define L3_OUT_CH 64\n#define L3_IN_CH 32\n#define L3_K 3\n\n")
    f.write("static const int layer3_weights[64][32][3][3] = {\n")
    for oc in range(64):
        f.write("  {\n")
        for ic in range(32):
            f.write("    {")
            for kh in range(3):
                f.write("{" + ",".join(str(int(x)) for x in w_t[oc,ic,kh,:]) + "}")
                if kh < 2: f.write(",")
            f.write("}")
            if ic < 31: f.write(",")
            f.write("\n")
        f.write("  }")
        if oc < 63: f.write(",")
        f.write("\n")
    f.write("};\n\n#endif\n")
print("Wrote weights_layer3.h")

# Compute per-channel Q31 multipliers
M_int = []
for ch in range(64):
    real = (in_scale * w_scales[ch]) / out_scale
    m = int(round(real * (1 << 31)))
    if m >= (1 << 31): m -= (1 << 32)
    M_int.append(m)

with open('E:/Capstone/vitis/conv_layer_real/layer3_quant.h', 'w') as f:
    f.write("// Auto-generated: Layer 3 quant params\n")
    f.write("#ifndef LAYER3_QUANT_H\n#define LAYER3_QUANT_H\n\n")
    f.write(f"#define L3_IN_ZP   {int(in_zp)}\n")
    f.write(f"#define L3_OUT_ZP  {int(out_zp)}\n")
    f.write(f"#define L3_ACT_MIN {int(-128)}\n")
    f.write(f"#define L3_ACT_MAX {int(127)}\n")
    f.write(f"#define L3_PAD 1\n\n")
    f.write("static const int L3_BIAS[64] = {" + ",".join(str(int(x)) for x in b) + "};\n")
    f.write("static const int L3_MULT[64] = {" + ",".join(str(x) for x in M_int) + "};\n")
    f.write("\n#endif\n")
print("Wrote layer3_quant.h")