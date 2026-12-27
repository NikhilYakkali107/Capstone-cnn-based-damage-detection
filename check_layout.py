import numpy as np, tensorflow as tf

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
d = interp.get_tensor_details()
w = interp.get_tensor(13).astype(np.int32)
raw = np.loadtxt('E:/Capstone/golden/golden_input.txt', dtype=int)
IN_ZP = -128

def calc(inp, oh, ow, oc):
    s = 0
    for ic in range(3):
        for kr in range(3):
            for kc in range(3):
                ih, iw = oh+kr-1, ow+kc-1
                x = int(inp[ih,iw,ic]) if (0 <= ih < 128 and 0 <= iw < 128) else IN_ZP
                s += (x - IN_ZP) * int(w[oc,kr,kc,ic])
    return s

A = raw.reshape(128,128,3)                              # NHWC
B = np.transpose(raw.reshape(3,128,128), (1,2,0))       # CHW -> NHWC

print("sum[0,0,0]  NHWC:", calc(A,0,0,0),  "  CHW:", calc(B,0,0,0))
print("sum[64,64,0] NHWC:", calc(A,64,64,0), "  CHW:", calc(B,64,64,0))
print("Reference expects: 59790 / 42606")
print("HLS produced:      59185 / 46676")
