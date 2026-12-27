import re, numpy as np

with open('E:/Capstone/vitis/conv_layer_real/weights_layer1.h') as f:
    txt = f.read()

# Strip everything up to the opening brace of the array
body = txt.split('layer1_weights[16][3][3][3] = {', 1)[1]
# Take everything up to the closing "};"
body = body.split('};', 1)[0]
# Now find all integers in the body (these are ALL weight values, no dims)
nums = [int(x) for x in re.findall(r'-?\d+', body)]
print("total weight values extracted:", len(nums))
assert len(nums) == 432, f"expected 432, got {len(nums)}"

w = np.array(nums, dtype=np.int32).reshape(16, 3, 3, 3)
print("w[0][0][0] =", w[0,0,0].tolist())   # ic=0, kh=0, kw=0..2
print("w[0][1][0] =", w[0,1,0].tolist())   # ic=1, kh=0, kw=0..2
print("w[0][2][0] =", w[0,2,0].tolist())   # ic=2, kh=0, kw=0..2

# Load tflite and compare
try:
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
    interp.allocate_tensors()
    details = interp.get_tensor_details()
    for d in details:
        if 'conv' in d['name'].lower() and 'weight' in d['name'].lower():
            print("weight tensor:", d['name'], "shape:", d['shape'])
            tw = interp.get_tensor(d['index'])
            # TFLite stores as int8 (values 0..255 or -128..127)
            print("tflite w shape:", tw.shape)
            print("tflite w[0,0,0,:] =", tw[0,0,0,:].tolist())
            print("tflite w[0,1,0,:] =", tw[0,1,0,:].tolist())
            break
except Exception as e:
    print("tflite load failed:", e)