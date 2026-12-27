import numpy as np, tensorflow as tf, itertools

# Golden raw
inp_raw = np.loadtxt('E:/Capstone/golden/golden_input.txt', dtype=int)
out_raw = np.loadtxt('E:/Capstone/golden/golden_output.txt', dtype=int)

interp = tf.lite.Interpreter(model_path='E:/Capstone/models/quantized_model.tflite')
interp.allocate_tensors()

def run_layer1(inp_nhwc):
    # Layer 1: CONV_2D(input=0, w=13, b=12) -> output=14
    # We can only get tensor 14 by running the full model? No - TFLite doesn't expose intermediates.
    # Trick: set input, invoke, get output -> full model output is [1,4], not tensor 14.
    # So compute layer 1 by hand using the exact TFLite int8 reference math:
    w = interp.get_tensor(13).astype(np.int32)     # [16][3][3][3]
    b = interp.get_tensor(12).astype(np.int32)     # [16]
    inp_det = interp.get_input_details()[0]
    out_t = interp.get_tensor_details()[14]
    in_scale = inp_det['quantization'][0]; in_zp = inp_det['quantization'][1]
    out_scale = out_t['quantization'][0]; out_zp = out_t['quantization'][1]
    # Per-channel weight scales
    w_scales = []
    for ch in range(16):
        # TFLite weight tensor has one scale per output channel
        w_scales.append(interp.get_tensor_details()[13].get('quantization_parameters', {}).get('scales', [None]*16)[ch]
                        if 'quantization_parameters' in interp.get_tensor_details()[13] else None)
    # Fallback: use M_int from header
    M = [1954277821,2021757390,1402607720,1905541340,1750524563,1300039756,2137786907,1889779979,
         1106876119,1970440299,1320660700,2027649318,1138109125,1847586790,1212576981,1364379515]
    S = [-9,-9,-9,-9,-9,-8,-9,-9,-8,-9,-9,-9,-8,-9,-8,-9]
    OUT = np.zeros((128,128,16), dtype=np.int32)
    for oc in range(16):
        for oh in range(128):
            for ow in range(128):
                s = 0
                for ic in range(3):
                    for kr in range(3):
                        for kc in range(3):
                            ih = oh + kr - 1; iw = ow + kc - 1
                            x = inp_nhwc[ih, iw, ic] if (0<=ih<128 and 0<=iw<128) else -128
                            s += (x - (-128)) * int(w[oc,kr,kc,ic])
                v = s + b[oc]
                prod = (v * M[oc]) >> 31
                sh = S[oc]
                q = prod >> (-sh) if sh < 0 else prod << sh
                o = q + (-128)
                o = max(-128, min(127, o))
                OUT[oh,ow,oc] = o
    return OUT

# Try input as NHWC (reshape 128,128,3)
inp_nhwc = inp_raw.reshape(128,128,3).astype(np.int8)
out_nhwc = run_layer1(inp_nhwc)
print("Layer1 output (NHWC input) shape:", out_nhwc.shape)
print("  [0,0,:4] =", out_nhwc[0,0,:4].tolist())

# Try input as CHW (reshape 3,128,128 then transpose to NHWC)
inp_chw = inp_raw.reshape(3,128,128)
inp_nhwc_from_chw = np.transpose(inp_chw,(1,2,0)).astype(np.int8)
out2_nhwc = run_layer1(inp_nhwc_from_chw)
print("Layer1 output (CHW-then-NHWC input) shape:", out2_nhwc.shape)
print("  [0,0,:4] =", out2_nhwc[0,0,:4].tolist())

# Golden out (raw, 262144 values). Try NHWC interpretation vs CHW interpretation
gold_nhwc = out_raw.reshape(128,128,16)
gold_chw  = out_raw.reshape(16,128,128)

def compare(name, a, b):
    d = np.abs(a.astype(np.int32) - b.astype(np.int32))
    print(f"{name}: mismatches={np.sum(d>0)}, maxdiff={d.max()}")

print("\n--- Comparisons ---")
compare("gold(nhwc) vs out2 (CHW-read input)", gold_nhwc, out2_nhwc)
compare("gold(nhwc) vs out1 (NHWC-read input)", gold_nhwc, out_nhwc)
# CHW golden -> convert to NHWC
gold_chw_to_nhwc = np.transpose(gold_chw, (1,2,0))
compare("gold(chw->nhwc) vs out2 (CHW-read input)", gold_chw_to_nhwc, out2_nhwc)
compare("gold(chw->nhwc) vs out1 (NHWC-read input)", gold_chw_to_nhwc, out_nhwc)