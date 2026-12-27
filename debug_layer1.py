import numpy as np

# Load golden input (NHWC: 128*128*3)
inp = np.loadtxt('E:/Capstone/golden/golden_input.txt', dtype=int)
print("input raw len:", inp.shape)

# Load golden output
out = np.loadtxt('E:/Capstone/golden/golden_output.txt', dtype=int)
print("output raw len:", out.shape)

# Reconstruct input as NHWC
inp_nhwc = inp.reshape(128, 128, 3)
print("input[0,0,:] =", inp_nhwc[0, 0, :])
print("input[0,1,:] =", inp_nhwc[0, 1, :])

# Also try CHW interpretation
inp_chw = inp.reshape(3, 128, 128)
print("as CHW, input[:,0,0] =", inp_chw[:, 0, 0])

# Load weights (assume weights_layer1.h has a 16x3x3x3 array)
# We'll extract numbers from the header
import re
with open('E:/Capstone/vitis/conv_layer_real/weights_layer1.h', 'r') as f:
    txt = f.read()
nums = [int(x) for x in re.findall(r'-?\d+', txt) if abs(int(x)) < 200]
# Should have 16*3*3*3 = 432 weight values (plus maybe dimension ints)
print("num weight-like ints found:", len(nums))
# If 432, reshape
if len(nums) >= 432:
    w = np.array(nums[:432]).reshape(16, 3, 3, 3)

# First output pixel [0][0][0]: SAME pad, so the 3x3 window is centered at input (0,0)
# with pad=1, the window covers input rows -1..1, cols -1..1, zero-padded
# Only the [1..1] region overlaps (indices 0 for row/col)
bias0 = -21990
M0 = 1954277821
S0 = -9
IN_ZP = -128
OUT_ZP = -128

# Try NHWC interpretation
def conv_pixel(inp_hwc, w, ch, oh, ow):
    s = 0
    for ic in range(3):
        for kr in range(3):
            for kc in range(3):
                ih = oh + kr - 1
                iw = ow + kc - 1
                if 0 <= ih < 128 and 0 <= iw < 128:
                    x = inp_hwc[ih, iw, ic]
                else:
                    x = 0
                s += (x - IN_ZP) * w[ch, ic, kr, kc]
    return s

s_nhwc = conv_pixel(inp_nhwc, w, 0, 0, 0)
print("sum for [0,0,0] (NHWC):", s_nhwc)

v = s_nhwc + bias0
prod = (v * M0) >> 31
q = prod >> (-S0) if S0 < 0 else prod << S0
outv = q + OUT_ZP
print("v:", v, "prod:", prod, "q:", q, "outv:", outv)
print("golden out[0,0,0] =", out[0])
print("golden out[0,1,0] =", out[1])