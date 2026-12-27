import numpy as np, tensorflow as tf

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()
d = interp.get_tensor_details()
w = interp.get_tensor(13).astype(np.int32)
b = interp.get_tensor(12).astype(np.int32)
w_scales = d[13]['quantization_parameters']['scales']
in_scale = interp.get_input_details()[0]['quantization'][0]
out_scale = d[14]['quantization_parameters']['scales'][0]
in_zp = -128
out_zp = -128

# Load golden input as CHW (3,128,128) then to NHWC
inp_chw = np.loadtxt('E:/Capstone/golden/golden_input.txt', dtype=int).reshape(3,128,128)
inp = np.transpose(inp_chw, (1,2,0))   # NHWC

gold = np.loadtxt('E:/Capstone/golden/golden_output.txt', dtype=int).reshape(16,128,128)

M_int = [3816949,3948745,2739468,3721760,3418993,5078280,4175365,3690976,
         4323735,3848516,2579416,3960252,4445739,3608568,4736629,2664804]

def calc(oh, ow, oc):
    s = 0
    for ic in range(3):
        for kr in range(3):
            for kc in range(3):
                ih, iw = oh+kr-1, ow+kc-1
                x = int(inp[ih,iw,ic]) if (0<=ih<128 and 0<=iw<128) else in_zp
                s += (x - in_zp) * int(w[oc,kr,kc,ic])
    v = s + int(b[oc])
    if v >= 0:
        prod = (v * M_int[oc] + (1<<30)) >> 31
    else:
        prod = -(((-v) * M_int[oc] + (1<<30)) >> 31)
    o = prod + out_zp
    o = max(-128, min(127, o))
    return s, v, prod, o

# Test edge pixel and interior pixel
for (oh,ow,oc) in [(0,0,0), (0,0,6), (0,0,8), (64,64,0), (64,64,8), (100,100,8)]:
    s, v, prod, o = calc(oh,ow,oc)
    print(f"[{oh:3d},{ow:3d},ch{oc:2d}]  sum={s:8d}  v={v:8d}  prod={prod:6d}  out={o:4d}  golden={gold[oc,oh,ow]:4d}  {'OK' if o==gold[oc,oh,ow] else 'MISMATCH'}")