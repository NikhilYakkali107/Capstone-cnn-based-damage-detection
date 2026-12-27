r"""
make_golden_layer1.py
----------------------
Builds the "answer key" for layer 1 of your quantized CNN, so the HLS design
can later be checked against the REAL model, not just against itself.

What it does:
  1. Loads quantized_model.tflite and runs ONE real image through it.
  2. Captures layer 1's actual int8 output (after bias + ReLU + requantize).
  3. Re-computes layer 1 by hand in numpy using exactly the integer math the
     hardware will have to do (input offset, zero padding, int8 x int8 -> int32
     accumulate, + bias, per-channel requantize, ReLU clamp).
  4. Compares the two. If they match, we know the math is understood correctly
     and the HLS version only has to copy it.
  5. Writes files the HLS testbench can read:
        golden_input.txt   (int8, channel-first, one value per line)
        golden_output.txt  (int8, TFLite's real layer-1 output, channel-first)
        layer1_quant.h     (bias, multipliers, shifts, zero points)

Usage:
    python scripts\make_golden_layer1.py --model models\quantized_model.tflite --image path\to\any_image.jpg
"""

import argparse
import math
import os

import numpy as np


# --------------------------------------------------------------------------
# Integer math that mirrors TensorFlow Lite's quantized kernels
# --------------------------------------------------------------------------

def quantize_multiplier(real_multiplier):
    """Split a real number into (int32 multiplier, shift) like TFLite does:
    real = multiplier * 2^(shift - 31), multiplier in [2^30, 2^31)."""
    if real_multiplier == 0.0:
        return 0, 0
    mantissa, exponent = math.frexp(real_multiplier)   # real = mantissa * 2^exponent
    q = int(round(mantissa * (1 << 31)))
    if q == (1 << 31):
        q //= 2
        exponent += 1
    return q, exponent


def saturating_rounding_doubling_high_mul(a, b):
    """gemmlowp's SaturatingRoundingDoublingHighMul, vectorised (int64 math)."""
    ab = a.astype(np.int64) * np.int64(b)
    nudge = np.where(ab >= 0, (1 << 30), 1 - (1 << 30)).astype(np.int64)
    t = ab + nudge
    # C-style division by 2^31 truncates toward zero
    return np.where(t >= 0, t >> 31, -((-t) >> 31)).astype(np.int64)


def rounding_divide_by_pot(x, exponent):
    """gemmlowp's RoundingDivideByPOT (round half away from zero)."""
    if exponent == 0:
        return x
    mask = (1 << exponent) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (x < 0).astype(np.int64)
    return (x >> exponent) + (remainder > threshold).astype(np.int64)


def multiply_by_quantized_multiplier(acc, multiplier, shift):
    left_shift = shift if shift > 0 else 0
    right_shift = 0 if shift > 0 else -shift
    scaled = acc.astype(np.int64) * (1 << left_shift)
    high = saturating_rounding_doubling_high_mul(scaled, multiplier)
    return rounding_divide_by_pot(high, right_shift)


def layer1_reference(q_in_hwc, weights_ohwi, bias, in_zp, mults, shifts, out_zp, pad, relu):
    """Bit-exact model of one quantized conv layer (stride 1).
    q_in_hwc: int8 input  [H, W, Cin]
    weights_ohwi: int8 weights [Cout, kh, kw, Cin]  (weight zero point = 0)
    Returns int8 output [Hout, Wout, Cout]."""
    H, W, Cin = q_in_hwc.shape
    Cout, kh, kw, _ = weights_ohwi.shape

    x = q_in_hwc.astype(np.int32) - int(in_zp)          # input offset
    if pad > 0:
        x = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))  # zero padding in offset domain
    Hout, Wout = x.shape[0] - kh + 1, x.shape[1] - kw + 1

    acc = np.zeros((Hout, Wout, Cout), dtype=np.int64)
    for i in range(kh):
        for j in range(kw):
            patch = x[i:i + Hout, j:j + Wout, :].astype(np.int64)         # [Hout, Wout, Cin]
            w_ij = weights_ohwi[:, i, j, :].astype(np.int64)              # [Cout, Cin]
            acc += patch @ w_ij.T
    acc += bias.astype(np.int64)

    out = np.zeros_like(acc)
    for oc in range(Cout):
        out[:, :, oc] = multiply_by_quantized_multiplier(acc[:, :, oc], int(mults[oc]), int(shifts[oc]))
    out = out + int(out_zp)

    lo = max(-128, int(out_zp)) if relu else -128
    return np.clip(out, lo, 127).astype(np.int8)


# --------------------------------------------------------------------------
# TFLite model access
# --------------------------------------------------------------------------

def load_interpreter(path):
    import tensorflow as tf
    try:
        resolver = tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        interp = tf.lite.Interpreter(model_path=path,
                                     experimental_preserve_all_tensors=True,
                                     experimental_op_resolver_type=resolver)
    except (TypeError, AttributeError):
        print("WARNING: this TensorFlow version can't preserve intermediate tensors; "
              "layer-1 output may be unreliable.")
        interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    return interp


def find_layer1_tensors(interp):
    """Returns (weight_detail, bias_idx, out_detail). Uses the op graph when
    possible, falls back to shape heuristics."""
    details = {t["index"]: t for t in interp.get_tensor_details()}

    # Weight tensor of the first conv layer: 4-D, small square kernel, sorted by input channels
    cands = [t for t in details.values()
             if len(t["shape"]) == 4 and t["shape"][1] <= 11 and t["shape"][2] <= 11 and t["shape"][0] > 1]
    cands.sort(key=lambda t: t["shape"][-1])
    if not cands:
        raise RuntimeError("No conv weight tensors found.")
    w = cands[0]

    try:
        for op in interp._get_ops_details():
            ins = list(op["inputs"])
            if op["op_name"].upper().startswith("CONV") and len(ins) >= 3 and ins[1] == w["index"]:
                print(f"Found conv op via op graph: {op['op_name']} inputs={ins} outputs={list(op['outputs'])}")
                return w, ins[2], details[int(op["outputs"][0])]
    except Exception as e:
        print(f"(op-graph lookup unavailable: {e}; using shape heuristics)")

    cout = int(w["shape"][0])
    bias = [t for t in details.values() if t["dtype"] == np.int32 and tuple(t["shape"]) == (cout,)]
    outs = [t for t in details.values()
            if len(t["shape"]) == 4 and t["shape"][-1] == cout and t["shape"][1] > 11 and t["index"] > w["index"]]
    if not bias or not outs:
        raise RuntimeError("Could not locate bias/output tensors; paste the tensor list to Claude.")
    return w, bias[0]["index"], outs[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True, help="Any real image (jpg/png).")
    ap.add_argument("--outdir", default="golden")
    ap.add_argument("--img_size", type=int, default=128)
    args = ap.parse_args()

    import tensorflow as tf
    os.makedirs(args.outdir, exist_ok=True)

    interp = load_interpreter(args.model)
    in_d = interp.get_input_details()[0]
    w_d, bias_idx, out_d = find_layer1_tensors(interp)

    in_scale, in_zp = in_d["quantization"]
    out_scale, out_zp = out_d["quantization"]
    qp = w_d["quantization_parameters"]
    w_scales = np.array(qp["scales"], dtype=np.float64)
    weights = interp.get_tensor(w_d["index"]).astype(np.int8)            # [Cout, kh, kw, Cin]
    bias = interp.get_tensor(bias_idx).astype(np.int64)
    Cout = weights.shape[0]
    if w_scales.size == 1:
        w_scales = np.repeat(w_scales, Cout)
    assert np.all(np.array(qp["zero_points"]) == 0), "Weight zero points are not all 0 -- tell Claude."

    print(f"\nInput  tensor {in_d['index']}: shape={in_d['shape']} scale={in_scale} zero_point={in_zp}")
    print(f"Weight tensor {w_d['index']}: shape={weights.shape} per-channel scales={'yes' if w_scales.size > 1 else 'no'}")
    print(f"Bias   tensor {bias_idx}: shape={bias.shape}")
    print(f"Output tensor {out_d['index']}: shape={out_d['shape']} scale={out_scale} zero_point={out_zp}")

    # ---- real image -> int8 input exactly as the quantized model expects ----
    img = tf.keras.utils.load_img(args.image, target_size=(args.img_size, args.img_size))
    px = tf.keras.utils.img_to_array(img) / 255.0
    q_in = np.clip(np.round(px / in_scale) + in_zp, -128, 127).astype(np.int8)   # [H, W, 3]

    interp.set_tensor(in_d["index"], q_in[None, ...])
    interp.invoke()
    tfl_out = interp.get_tensor(out_d["index"])[0]                                # [H', W', Cout] int8

    # ---- hand-built reference ----
    pad = (weights.shape[1] - 1) // 2 if tfl_out.shape[0] == q_in.shape[0] else 0
    real_mult = in_scale * w_scales / out_scale
    qm = [quantize_multiplier(float(m)) for m in real_mult]
    mults = np.array([a for a, _ in qm], dtype=np.int64)
    shifts = np.array([b for _, b in qm], dtype=np.int64)

    print(f"\nPadding used by TFLite: {'SAME (pad=%d)' % pad if pad else 'VALID (pad=0)'}")
    results = {}
    for relu in (True, False):
        ref = layer1_reference(q_in, weights, bias, in_zp, mults, shifts, out_zp, pad, relu)
        diff = np.abs(ref.astype(int) - tfl_out.astype(int))
        results[relu] = (int((diff != 0).sum()), int(diff.max()), ref)
        print(f"  reference with ReLU clamp={relu!s:5}: mismatches={results[relu][0]} of {diff.size}, max |diff|={results[relu][1]}")

    best_relu = min(results, key=lambda r: results[r][0])
    mism, maxd, _ = results[best_relu]
    if mism == 0:
        print("\nRESULT: my integer model matches TFLite's real layer-1 output EXACTLY.")
    else:
        print(f"\nRESULT: {mism} values differ (max diff {maxd}). Paste this output to Claude -- do not move on yet.")

    # ---- write files for the HLS testbench ----
    np.savetxt(os.path.join(args.outdir, "golden_input.txt"),
               np.transpose(q_in, (2, 0, 1)).reshape(-1), fmt="%d")
    np.savetxt(os.path.join(args.outdir, "golden_output.txt"),
               np.transpose(tfl_out, (2, 0, 1)).reshape(-1), fmt="%d")

    act_min = max(-128, int(out_zp)) if best_relu else -128
    with open(os.path.join(args.outdir, "layer1_quant.h"), "w") as f:
        f.write("// Auto-generated by make_golden_layer1.py\n")
        f.write(f"// in_scale={in_scale}  out_scale={out_scale}\n")
        f.write("#ifndef LAYER1_QUANT_H\n#define LAYER1_QUANT_H\n\n")
        f.write(f"#define L1_IN_ZP    {int(in_zp)}\n")
        f.write(f"#define L1_OUT_ZP   {int(out_zp)}\n")
        f.write(f"#define L1_ACT_MIN  {act_min}\n")
        f.write("#define L1_ACT_MAX  127\n")
        f.write(f"#define L1_PAD      {pad}\n\n")
        f.write(f"static const int L1_BIAS[{Cout}]  = {{{', '.join(str(int(b)) for b in bias)}}};\n")
        f.write(f"static const int L1_MULT[{Cout}]  = {{{', '.join(str(int(m)) for m in mults)}}};\n")
        f.write(f"static const int L1_SHIFT[{Cout}] = {{{', '.join(str(int(s)) for s in shifts)}}};\n\n")
        f.write("#endif\n")

    print(f"\nWrote {args.outdir}\\golden_input.txt, golden_output.txt, layer1_quant.h")


if __name__ == "__main__":
    main()
