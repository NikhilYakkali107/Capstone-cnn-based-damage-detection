import numpy as np, tensorflow as tf

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
d = interp.get_tensor_details()
w_scales = d[13]['quantization_parameters']['scales']
in_scale = interp.get_input_details()[0]['quantization'][0]
out_scale = d[14]['quantization_parameters']['scales'][0]
bias = interp.get_tensor(12).astype(np.int64)

M_int = []
for ch in range(16):
    real = (in_scale * w_scales[ch]) / out_scale
    m = int(round(real * (1 << 31)))
    if m >= (1 << 31): m -= (1 << 32)
    M_int.append(m)

with open('E:/Capstone/vitis/conv_layer_real/layer1_quant.h', 'w') as f:
    f.write("// Auto-generated: TFLite-exact Q31 multipliers (no separate shift)\n")
    f.write("#ifndef LAYER1_QUANT_H\n#define LAYER1_QUANT_H\n\n")
    f.write("#define L1_IN_ZP    -128\n")
    f.write("#define L1_OUT_ZP   -128\n")
    f.write("#define L1_ACT_MIN  -128\n")
    f.write("#define L1_ACT_MAX   127\n")
    f.write("#define L1_PAD       1\n\n")
    f.write("static const int L1_BIAS[16] = {" + ",".join(str(int(x)) for x in bias) + "};\n")
    f.write("static const int L1_MULT[16] = {" + ",".join(str(x) for x in M_int) + "};\n")
    f.write("\n#endif\n")
print("Wrote layer1_quant.h")
print("M_int =", M_int)