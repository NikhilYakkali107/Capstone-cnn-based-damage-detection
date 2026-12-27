import numpy as np, tensorflow as tf

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
d = interp.get_tensor_details()

# Dense 1
w1 = interp.get_tensor(7).astype(np.int8)      # shape (64, 16384)
b1 = interp.get_tensor(6).astype(np.int32)
w1_scales = d[7]['quantization_parameters']['scales']
in1_q = d[23]['quantization_parameters'] 
out1_q = d[24]['quantization_parameters'] 
in1_s, in1_zp = in1_q['scales'][0], in1_q['zero_points'][0]
out1_s, out1_zp = out1_q['scales'][0], out1_q['zero_points'][0]

M1 = []
for ch in range(64):
    real = (in1_s * w1_scales[ch]) / out1_s
    M1.append(int(round(real * (1 << 31))))

# Dense 2
w2 = interp.get_tensor(5).astype(np.int8)      # shape (4, 64)
b2 = interp.get_tensor(4).astype(np.int32)
w2_scales = d[5]['quantization_parameters']['scales']
in2_q = d[24]['quantization_parameters']
out2_q = d[25]['quantization_parameters']
in2_s, in2_zp = in2_q['scales'][0], in2_q['zero_points'][0]
out2_s, out2_zp = out2_q['scales'][0], out2_q['zero_points'][0]

M2 = []
for ch in range(4):
    real = (in2_s * w2_scales[ch]) / out2_s
    M2.append(int(round(real * (1 << 31))))

# Write quant header
with open('E:/Capstone/vitis/conv_layer_real/dense_quant.h', 'w') as f:
    f.write("#ifndef DENSE_QUANT_H\n#define DENSE_QUANT_H\n\n")
    f.write(f"#define D1_IN_ZP {in1_zp}\n#define D1_OUT_ZP {out1_zp}\n")
    f.write("static const int D1_BIAS[64] = {" + ",".join(str(int(x)) for x in b1) + "};\n")
    f.write("static const int D1_MULT[64] = {" + ",".join(str(x) for x in M1) + "};\n\n")
    f.write(f"#define D2_IN_ZP {in2_zp}\n#define D2_OUT_ZP {out2_zp}\n")
    f.write("static const int D2_BIAS[4] = {" + ",".join(str(int(x)) for x in b2) + "};\n")
    f.write("static const int D2_MULT[4] = {" + ",".join(str(x) for x in M2) + "};\n\n")
    f.write("#endif\n")

# Write weights header (correctly, using signed char)
with open('E:/Capstone/vitis/conv_layer_real/dense_weights.h', 'w') as f:
    f.write("#ifndef DENSE_WEIGHTS_H\n#define DENSE_WEIGHTS_H\n\n")
    f.write("static const signed char W1[64][16384] = {\n")
    for c in range(64):
        # TFLite stores as int8; write each value as signed int
        row = [str(int(x)) for x in w1[c,:]]
        f.write("  {" + ",".join(row) + "},\n")
    f.write("};\n\n")
    f.write("static const signed char W2[4][64] = {\n")
    for c in range(4):
        row = [str(int(x)) for x in w2[c,:]]
        f.write("  {" + ",".join(row) + "},\n")
    f.write("};\n\n#endif\n")

print("Wrote dense_quant.h and dense_weights.h (corrected)")