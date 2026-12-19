class _Rec:
    def __init__(self, s):
        self.s = s; self.feeds = []
    def run(self, o, f):
        self.feeds.append(f); return self.s.run(o, f)
def _capture():
    saved = sess["FP32"]; rec = _Rec(saved); sess["FP32"] = rec
    try:
        run_point(-6.5, "LS nn", 1000)
    finally:
        sess["FP32"] = saved
    return rec.feeds[0]
import os, math, csv, traceback
import numpy as np, pandas as pd, onnx, onnxruntime as ort
from onnx import numpy_helper, NodeProto, TensorProto
exec(open("precision_run_lsnn.py", encoding="utf-8-sig").read().split("rows = []")[0])

SRC = "neural_rx_static_int8_fixed.onnx"
GROUPS = ["inputs", "state_init", "cgnn_it", "cgnn_it_1", "readout_ch_est", "readout_ll_rs"]

def stage_of(name):
    if "/cgnn_it_1/" in name: return "cgnn_it_1"
    if "/cgnn_it/" in name: return "cgnn_it"
    if "readout_ch_est" in name: return "readout_ch_est"
    if "readout_ll_rs" in name: return "readout_ll_rs"
    if "state_init" in name: return "state_init"
    return None

def cp(x, cls):
    y = cls(); y.CopyFrom(x); return y

def deq(d, init):
    x = numpy_helper.to_array(init[d.input[0]]).astype(np.float32)
    s = numpy_helper.to_array(init[d.input[1]]).astype(np.float32)
    zp = numpy_helper.to_array(init[d.input[2]]).astype(np.float32) if len(d.input) > 2 and d.input[2] else np.float32(0)
    axis = next((a.i for a in d.attribute if a.name == "axis"), 1)
    if np.ndim(s) > 0 and s.size > 1:
        sh = [1] * x.ndim; sh[axis] = -1
        s = s.reshape(sh)
        if np.ndim(zp) > 0: zp = np.asarray(zp).reshape(sh)
    return (x - zp) * s

def build(group, out):
    m = onnx.load(SRC); g = m.graph
    init = {t.name: t for t in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    gin = {i.name for i in g.input}
    st = {"w": 0, "a": 0, "in": 0, "skip": 0}
    if group == "inputs":
        for d in [n for n in g.node if n.op_type == "DequantizeLinear"]:
            q = prod.get(d.input[0])
            if q is not None and q.op_type == "QuantizeLinear" and q.input[0] in gin:
                src = q.input[0]; st["in"] += 1
                for n in g.node:
                    for k, x in enumerate(n.input):
                        if x == d.output[0]: n.input[k] = src
    else:
        cache = {}; newinit = []
        for n in [n for n in g.node if n.op_type in ("Conv", "MatMul") and stage_of(n.name) == group]:
            for k, x in enumerate(list(n.input)):
                d = prod.get(x)
                if d is None or d.op_type != "DequantizeLinear": continue
                src = d.input[0]
                if src in init:
                    if x not in cache:
                        try:
                            arr = deq(d, init)
                        except KeyError:
                            st["skip"] += 1; continue
                        nm = x + "_abl"
                        newinit.append(numpy_helper.from_array(arr.astype(np.float32), nm))
                        cache[x] = nm
                    n.input[k] = cache[x]; st["w"] += 1
                elif src in prod and prod[src].op_type == "QuantizeLinear":
                    n.input[k] = prod[src].input[0]; st["a"] += 1
        g.initializer.extend(newinit)
    while True:
        used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
        keep = [n for n in g.node if any(o in used for o in n.output)]
        if len(keep) == len(g.node): break
        nodes = [cp(n, NodeProto) for n in keep]
        del g.node[:]; g.node.extend(nodes)
    used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
    inits = [cp(t, TensorProto) for t in g.initializer if t.name in used]
    del g.initializer[:]; g.initializer.extend(inits)
    try:
        onnx.checker.check_model(m)
    except Exception as e:
        print("checker warning:", str(e)[:150])
    onnx.save(m, out)
    return st

def mkfeeds(s, seed=0):
    rng = np.random.default_rng(seed); f = {}
    for inp in s.get_inputs():
        shp = [d if isinstance(d, int) else 1 for d in inp.shape]
        nm = inp.name
        if nm == "dmrs_ofdm_pos": v = np.array([2, 6, 9], np.int32)
        elif nm == "dmrs_subcarrier_pos": v = np.array([0, 2, 4, 6, 8, 10], np.int32)
        elif nm == "active_dmrs_ports": v = np.array([1.0], np.float32)
        else: v = None
        f[nm] = np.resize(v, shp).astype(v.dtype) if v is not None else rng.standard_normal(shp).astype(np.float32)
    return f

def validate(path):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    fd = _capture()
    ab = s.run(None, fd); i8 = sess["INT8"].run(None, fd); f3 = sess["FP32"].run(None, fd)
    dmax = max(float(np.abs(a - b).max()) for a, b in zip(ab, i8))
    d_abl = np.mean([np.abs(a - b).mean() for a, b in zip(ab, f3)])
    d_i8 = np.mean([np.abs(a - b).mean() for a, b in zip(i8, f3)])
    print(f"loads OK | max|abl-INT8|={dmax:.4g} | mean|abl-FP32|={d_abl:.4g} vs mean|INT8-FP32|={d_i8:.4g}", flush=True)
    return s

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

def adaptive():
    rows = []
    for snr in SNRS:
        n = e_f = e_i = b = 0
        while (e_f < TARGET_ERR or e_i < TARGET_ERR) and n < MAX_BLOCKS:
            seed = BASE + 10000 * b + int(round((snr + 10) * 100))
            r = run_point(snr, "LS nn", seed)
            n += N; e_f += r["FP32"]; e_i += r["INT8"]; b += 1
        rows.append((snr, n, e_f, e_i))
        print(f"  SNR {snr:6.2f}: n={n:6d} FP32 {e_f:4d} BLER {e_f/n:.4f} | INT8 {e_i:4d} BLER {e_i/n:.4f}", flush=True)
    return rows

def save(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["estimator", "snr_db", "n_blocks", "fp32_errs", "int8_errs", "fp32_bler", "int8_bler"])
        for snr, n, a, b in rows:
            w.writerow(["LS nn", snr, n, a, b, f"{a/n:.6f}", f"{b/n:.6f}"])

bd = pd.read_csv("precision_lsnn_025.csv")
base = shift_ci(list(bd.snr_db), bd.n_blocks, bd.fp32_errs, bd.int8_errs)
print(f"BASELINE LS-nn shift {base[0]:.3f} CI [{base[1]:.3f}, {base[2]:.3f}]", flush=True)
summary = [("baseline",) + base]

for g_ in GROUPS:
    csvp = f"ablate_{g_}_lsnn.csv"; onnxp = f"ablate_{g_}.onnx"
    try:
        if os.path.exists(csvp):
            d = pd.read_csv(csvp)
            rows = list(zip(d.snr_db, d.n_blocks, d.fp32_errs, d.int8_errs))
            print(f"=== {g_}: resumed from {csvp} ===", flush=True)
        else:
            print(f"=== {g_} ===", flush=True)
            st = build(g_, onnxp); print("edits:", st, flush=True)
            s = validate(onnxp)
            sess["INT8"] = s
            e = run_point(-6.5, "LS nn", 1000)
            ok = e["INT8"] != 553
            print(f"effect check seed1000 @-6.5: FP32 {e['FP32']} (expect 302) INT8 {e['INT8']} (baseline 553) -> {'ok' if ok else 'NO EFFECT, SKIPPING'}", flush=True)
            if not ok: continue
            rows = adaptive(); save(csvp, rows)
        r = shift_ci([x[0] for x in rows], [x[1] for x in rows], [x[2] for x in rows], [x[3] for x in rows])
        print(f"{g_}: shift {r[0]:.3f} CI [{r[1]:.3f}, {r[2]:.3f}] drop vs baseline {base[0]-r[0]:+.3f} dB", flush=True)
        summary.append((g_,) + r)
    except Exception:
        traceback.print_exc()

lines = ["=== SUMMARY (LS-nn, 10% BLER shift, paired seeds; drop>0 = stage's float restore reduces penalty) ==="]
for name, sh, lo, hi, nv in summary:
    lines.append(f"{name:16s} shift {sh:.3f} dB  CI [{lo:.3f}, {hi:.3f}]  drop {base[0]-sh:+.3f} dB  resamples {nv}")
open("ablate_summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
print("ALL DONE", flush=True)


