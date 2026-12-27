import numpy as np, tensorflow as tf

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
d = interp.get_tensor_details()

bias_raw = interp.get_tensor(12)                # raw int32 from tflite
bias_q = d[12]['quantization_parameters']['scales']
w_scales = d[13]['quantization_parameters']['scales']
in_scale = interp.get_input_details()[0]['quantization'][0]
out_scale = d[14]['quantization_parameters']['scales'][0]

print("Raw bias from TFLite tensor 12:")
print("  ", bias_raw.tolist())

print("\nBias quantization scales (per channel):")
print("  ", [f"{x:.3e}" for x in bias_q])

print("\nIf bias raw already includes bias_scale, they should be ~= raw:")
for ch in range(4):
    implied = bias_raw[ch] * bias_q[ch]
    print(f"  ch{ch}: raw={bias_raw[ch]:8d}  scale={bias_q[ch]:.3e}  implied_real={implied:.6e}")

print("\nHeader L1_BIAS values:")
hdr = [-21990, -2754, 3709, 3068, -9585, 4136, 13264, 3474, 2502, -13182, -42989, 921, -2336, 6237, 6268, -8128]
print("  ", hdr)

print("\nCompare header bias vs tflite raw bias (should match if header is raw int32):")
for ch in range(4):
    print(f"  ch{ch}: header={hdr[ch]:8d}  tflite_raw={bias_raw[ch]:8d}  {'MATCH' if hdr[ch]==int(bias_raw[ch]) else 'DIFF'}")

print("\nIf they match: bias is raw int32, and the post-op bias scale is wrong.")
print("If they differ: header stored bias in wrong units.")