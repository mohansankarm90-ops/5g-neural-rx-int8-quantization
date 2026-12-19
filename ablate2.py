import os, math, csv, traceback
import numpy as np, pandas as pd, onnx, onnxruntime as ort
from onnx import helper, numpy_helper
exec(open("precision_run_lsnn.py", encoding="utf-8-sig").read().split("rows = []")[0])
class _Rec:
    def __init__(self, s): self.s = s; self.feeds = []
    def run(self, o, f): self.feeds.append(f); return self.s.run(o, f)
def _capture():
    saved = sess["FP32"]; rec = _Rec(saved); sess["FP32"] = rec
    try: run_point(-6.5, "LS nn", 1000)
    finally: sess["FP32"] = saved
    return rec.feeds[0]
feeds = _capture()
ref = sess["FP32"].run(None, feeds)
ORIG_INT8 = sess["INT8"]
SRC = "neural_rx_static_int8_fixed.onnx"
BASE_MD = 0.2297
STAGES = ["state_init", "cgnn_it", "cgnn_it_1", "readout_ch_est", "readout_ll_rs"]
MARK = {"state_init": "/state_init/", "cgnn_it": "/cgnn_it/", "cgnn_it_1": "/cgnn_it_1/",
        "readout_ch_est": "readout_ch_est", "readout_ll_rs": "readout_ll_rs"}

def build(key, out):
    m = onnx.load(SRC); g = m.graph
    init = {t.name: t for t in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    newinit, relu_cache = [], {}
    stage = [n for n in g.node if n.op_type in ("Conv", "MatMul") and MARK[key] in n.name]
    for n in stage:
        for k, x in enumerate(list(n.input)):
            d = prod.get(x)
            if d is None or d.op_type != "DequantizeLinear": continue
            src = d.input[0]
            if src in init:
                arr = numpy_helper.to_array(init[d.input[0]]).astype(np.float32)
                s = numpy_helper.to_array(init[d.input[1]]).astype(np.float32)
                zp = numpy_helper.to_array(init[d.input[2]]).astype(np.float32) if len(d.input) > 2 and d.input[2] else np.float32(0)
                nm = x + "_abl"
                newinit.append(numpy_helper.from_array(((arr - zp) * s).astype(np.float32), nm))
                n.input[k] = nm
            elif src in prod and prod[src].op_type == "QuantizeLinear":
                q = prod[src]
                sc = float(numpy_helper.to_array(init[q.input[1]]).reshape(-1)[0])
                zp = float(numpy_helper.to_array(init[q.input[2]]).reshape(-1)[0]) if len(q.input) > 2 and q.input[2] else 0.0
                if abs(sc * (-128 - zp)) < 1e-9:
                    if q.name not in relu_cache:
                        rn = q.input[0] + "_relu"
                        i = next(j for j, nd in enumerate(g.node) if nd.name == q.name)
                        g.node.insert(i + 1, helper.make_node("Relu", [q.input[0]], [rn], name=q.name + "_relu"))
                        relu_cache[q.name] = rn
                    n.input[k] = relu_cache[q.name]
                else:
                    n.input[k] = q.input[0]
    g.initializer.extend(newinit)
    onnx.save(m, out)
    return len(stage), len(relu_cache), len(newinit)

def gate(key):
    nodes, nrelu, nw = build(key, f"abl2_{key}.onnx")
    s = ort.InferenceSession(f"abl2_{key}.onnx", providers=["CPUExecutionProvider"])
    o = s.run(None, feeds)
    md = float(np.mean([np.abs(a - b).mean() for a, b in zip(o, ref)]))
    sess["INT8"] = s
    try: e = run_point(-6.5, "LS nn", 1000)
    finally: sess["INT8"] = ORIG_INT8
    ok = 0.5 * BASE_MD <= md <= 2 * BASE_MD and e["INT8"] != 553
    print(f"{key}: nodes={nodes} relu={nrelu} w={nw} | mean|abl-FP32|={md:.4f} | seed1000 INT8={e['INT8']} (base 553) -> {'PASS' if ok else 'FAIL'}", flush=True)
    return s if ok else None

def adaptive():
    rows = []
    for snr in SNRS:
        n = e_f = e_i = b = 0
        while (e_f < TARGET_ERR or e_i < TARGET_ERR) and n < MAX_BLOCKS:
            seed = BASE + 10000 * b + int(round((snr + 10) * 100))
            r = run_point(snr, "LS nn", seed)
            n += N; e_f += r["FP32"]; e_i += r["INT8"]; b += 1
        rows.append((snr, n, e_f, e_i))
        print(f"  SNR {snr:6.2f}: n={n:6d} FP32 {e_f:4d} | INT8 {e_i:4d} BLER {e_i/n:.4f}", flush=True)
    return rows

def save(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["estimator", "snr_db", "n_blocks", "fp32_errs", "int8_errs", "fp32_bler", "int8_bler"])
        for snr, n, a, b in rows:
            w.writerow(["LS nn", snr, n, a, b, f"{a/n:.6f}", f"{b/n:.6f}"])

def cross(snrs, p, level=0.10):
    for j in range(len(p) - 1):
        a, b = p[j], p[j + 1]
        if a >= level > b and a > 0 and b > 0:
            t = (math.log10(level) - math.log10(a)) / (math.log10(b) - math.log10(a))
            return snrs[j] + t * (snrs[j + 1] - snrs[j])
    return None

def shift_ci(snrs, ns, ef, ei):
    ns = np.asarray(ns, float); ef = np.asarray(ef, float); ei = np.asarray(ei, float)
    pf = ef / ns; pi = ei / ns
    cf, ci = cross(snrs, list(pf)), cross(snrs, list(pi))
    if cf is None or ci is None: return (float("nan"),) * 3 + (0,)
    rng = np.random.default_rng(1); sh = []
    for _ in range(2000):
        bf = rng.binomial(ns.astype(int), pf) / ns
        bi = rng.binomial(ns.astype(int), pi) / ns
        a, b = cross(snrs, list(bf)), cross(snrs, list(bi))
        if a is not None and b is not None: sh.append(b - a)
    lo, hi = np.percentile(sh, [2.5, 97.5]) if sh else (float("nan"), float("nan"))
    return ci - cf, lo, hi, len(sh)

bd = pd.read_csv("precision_lsnn_025.csv")
base = shift_ci(list(bd.snr_db), bd.n_blocks, bd.fp32_errs, bd.int8_errs)
print(f"BASELINE shift {base[0]:.3f} CI [{base[1]:.3f}, {base[2]:.3f}]", flush=True)
summary = [("baseline",) + base]
if os.path.exists("ablate_inputs_lsnn.csv"):
    d = pd.read_csv("ablate_inputs_lsnn.csv")
    summary.append(("inputs",) + shift_ci(list(d.snr_db), d.n_blocks, d.fp32_errs, d.int8_errs))

for key in STAGES:
    csvp = f"abl2_{key}_lsnn.csv"
    try:
        if os.path.exists(csvp):
            d = pd.read_csv(csvp)
            rows = list(zip(d.snr_db, d.n_blocks, d.fp32_errs, d.int8_errs))
            print(f"{key}: resumed from {csvp}", flush=True)
        else:
            s = gate(key)
            if s is None:
                print(f"{key}: GATE FAILED, not reported", flush=True); continue
            sess["INT8"] = s
            try: rows = adaptive()
            finally: sess["INT8"] = ORIG_INT8
            save(csvp, rows)
        r = shift_ci([x[0] for x in rows], [x[1] for x in rows], [x[2] for x in rows], [x[3] for x in rows])
        print(f"{key}: shift {r[0]:.3f} CI [{r[1]:.3f}, {r[2]:.3f}] drop vs baseline {base[0]-r[0]:+.3f} dB", flush=True)
        summary.append((key,) + r)
    except Exception:
        traceback.print_exc()

lines = ["=== SUMMARY (LS-nn, 10% BLER shift; drop>0 = restoring this stage to float lowers the penalty) ==="]
for name, sh, lo, hi, nv in summary:
    lines.append(f"{name:16s} shift {sh:.3f} dB  CI [{lo:.3f}, {hi:.3f}]  drop {base[0]-sh:+.3f} dB  resamples {nv}")
open("ablate2_summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
print("ALL DONE", flush=True)
