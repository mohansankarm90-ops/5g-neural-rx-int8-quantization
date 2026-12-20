"""make_paper_assets.py: builds every figure and table from the verified data files.
Nothing is drawn by hand or by an image generator. Run from the project folder."""
import os, re, math, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG, TAB = "figures", "tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

def need(path):
    if not os.path.exists(path):
        raise SystemExit(f"Missing file: {path}")
    return path

def sha12(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12].upper()

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return max(0.0, c - h), min(1.0, c + h)

def crossing(snr, p, level=0.10):
    for j in range(len(p) - 1):
        a, b = p[j], p[j + 1]
        if a >= level > b and a > 0 and b > 0:
            t = (math.log10(level) - math.log10(a)) / (math.log10(b) - math.log10(a))
            return snr[j] + t * (snr[j + 1] - snr[j])
    return None

def boot(snr, ns, ef, ei, B=2000, seed=1):
    ns = np.asarray(ns, int); ef = np.asarray(ef, float); ei = np.asarray(ei, float)
    pf, pi = ef / ns, ei / ns
    cf, ci = crossing(snr, list(pf)), crossing(snr, list(pi))
    rng = np.random.default_rng(seed)
    sh = []
    for _ in range(B):
        a = crossing(snr, list(rng.binomial(ns, pf) / ns))
        b = crossing(snr, list(rng.binomial(ns, pi) / ns))
        if a is not None and b is not None:
            sh.append(b - a)
    lo, hi = np.percentile(sh, [2.5, 97.5])
    return cf, ci, ci - cf, lo, hi

def parse_genie_log(path):
    txt = open(path, encoding="utf-8", errors="ignore").read()
    m1 = re.search(r"Point estimates: FP32 (-?[\d.]+) dB \| INT8 (-?[\d.]+) dB \| shift (-?[\d.]+) dB", txt)
    m2 = re.search(r"Shift 95% bootstrap interval: \[(-?[\d.]+), (-?[\d.]+)\] dB", txt)
    if not (m1 and m2):
        return None
    return dict(fp32=float(m1.group(1)), int8=float(m1.group(2)), shift=float(m1.group(3)),
                lo=float(m2.group(1)), hi=float(m2.group(2)))

def parse_summary(path):
    pat = re.compile(r"^(\S+)\s+shift (-?[\d.]+) dB\s+CI \[(-?[\d.]+), (-?[\d.]+)\]\s+drop ([+-]?[\d.]+) dB")
    out = []
    for line in open(path, encoding="utf-8"):
        m = pat.search(line)
        if m:
            out.append(dict(name=m.group(1), shift=float(m.group(2)), lo=float(m.group(3)),
                            hi=float(m.group(4)), drop=float(m.group(5))))
    return out

GENIE_CSV = need("precision_points_400err.csv")
GENIE_LOG = need("p400f_out.txt")
G3_CSV = need("precision_points_300err.csv")
LSNN_CSV = need("precision_lsnn_025.csv")
SUMMARY = need("ablate2_summary.txt")

glog = parse_genie_log(GENIE_LOG)
if glog is None:
    raise SystemExit("Could not parse the genie shift from p400f_out.txt")
g = pd.read_csv(GENIE_CSV).sort_values("snr_db")
g3 = pd.read_csv(G3_CSV).sort_values("snr_db")
ls = pd.read_csv(LSNN_CSV).sort_values("snr_db")
abl = parse_summary(SUMMARY)

# Figure 1: BLER vs SNR with Wilson 95% intervals
snr = g.snr_db.values
fig, ax = plt.subplots(figsize=(6, 4))
for col_err, label, mk in [("fp32_errs", "FP32", "o"), ("int8_errs", "INT8", "s")]:
    k = g[col_err].values
    n = g.n_blocks.values
    p = k / n
    lo = np.array([wilson(a, b)[0] for a, b in zip(k, n)])
    hi = np.array([wilson(a, b)[1] for a, b in zip(k, n)])
    ax.errorbar(snr, p, yerr=[p - lo, hi - p], marker=mk, capsize=3, label=label)
ax.axhline(0.10, ls="--", color="gray", lw=1)
ax.axvline(glog["fp32"], color="C0", ls=":", lw=1)
ax.axvline(glog["int8"], color="C1", ls=":", lw=1)
ax.set_yscale("log")
ax.set_xlabel("SNR (dB)")
ax.set_ylabel("Block error rate")
ax.set_title("BLER vs SNR, genie CSI, 400 errors per precision")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{FIG}/fig1_bler_genie.{ext}", dpi=300)
plt.close(fig)

# Figure 2: threshold shifts with 95% intervals
DESC = {"inputs": "inputs unquantized", "state_init": "state_init float",
        "cgnn_it": "cgnn_it float", "cgnn_it_1": "cgnn_it_1 float"}
labels, s, lo, hi = [], [], [], []
labels.append("Genie CSI, 400 err (main)"); s.append(glog["shift"]); lo.append(glog["lo"]); hi.append(glog["hi"])
for r in abl:
    labels.append("LS-nn baseline, 300 err" if r["name"] == "baseline" else "LS-nn, " + DESC.get(r["name"], r["name"]))
    s.append(r["shift"]); lo.append(r["lo"]); hi.append(r["hi"])
s, lo, hi = np.array(s), np.array(lo), np.array(hi)
y = np.arange(len(labels))[::-1]
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.errorbar(s, y, xerr=[s - lo, hi - s], fmt="o", capsize=3)
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel("Threshold shift at 10% BLER (dB)\n(stage rows: shift with that stage restored to float)")
ax.set_title("INT8 threshold shift with 95% bootstrap intervals")
ax.grid(True, axis="x", alpha=0.3)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{FIG}/fig2_shift_forest.{ext}", dpi=300)
plt.close(fig)

# Figure 3: pipeline flowchart
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.set_xlim(-0.1, 10.1); ax.set_ylim(0, 4.4); ax.axis("off")
def box(x, yb, title, sub):
    ax.add_patch(FancyBboxPatch((x, yb), 2.3, 1.3, boxstyle="round,pad=0.05", fc="#eef3fb", ec="#334"))
    ax.text(x + 1.15, yb + 0.9, title, ha="center", va="center", fontsize=9, weight="bold")
    ax.text(x + 1.15, yb + 0.4, sub, ha="center", va="center", fontsize=7)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2))
box(0.2, 2.8, "1 Channel", "1x4 Rayleigh + AWGN")
box(2.7, 2.8, "2 Transmitter", "QPSK, LDPC (192,768)\n384 data REs")
box(5.2, 2.8, "3 Channel estimate", "genie CSI or LS-nn")
box(7.7, 2.8, "4 Receiver model", "FP32 or INT8 ONNX\nmodel")
box(7.7, 0.6, "5 LDPC decoder", "LLRs to information bits")
box(5.2, 0.6, "6 Block error count", "FP32 and INT8 on identical seeds")
box(2.7, 0.6, "7 Adaptive stop", "400 errors or 25,000 blocks")
box(0.2, 0.6, "8 10% crossing", "log-linear fit + bootstrap CI")
arrow(2.5, 3.45, 2.7, 3.45); arrow(5.0, 3.45, 5.2, 3.45); arrow(7.5, 3.45, 7.7, 3.45)
arrow(8.85, 2.8, 8.85, 1.9)
arrow(7.7, 1.25, 7.5, 1.25); arrow(5.2, 1.25, 5.0, 1.25); arrow(2.7, 1.25, 2.5, 1.25)
ax.text(5.0, 0.1, "Generated by make_paper_assets.py from the verified CSV and log files",
        ha="center", fontsize=7, style="italic")
for ext in ("png", "pdf"):
    fig.savefig(f"{FIG}/fig3_pipeline.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

# Table: results with source hashes
cols = ["Condition", "FP32 10% (dB)", "INT8 10% (dB)", "Shift (dB)", "95% CI (dB)", "Drop (dB)", "Source hash"]
rows = [["Genie CSI, 400 err (main)", f"{glog['fp32']:.3f}", f"{glog['int8']:.3f}", f"{glog['shift']:.3f}",
         f"[{glog['lo']:.3f}, {glog['hi']:.3f}]", "0.000", sha12(GENIE_CSV)]]
def bootrow(name, df, path):
    cf, ci, sh, lo_, hi_ = boot(df.snr_db.values, df.n_blocks.values, df.fp32_errs.values, df.int8_errs.values)
    return [name, f"{cf:.3f}", f"{ci:.3f}", f"{sh:.3f}", f"[{lo_:.3f}, {hi_:.3f}]", "n/a", sha12(path)]
rows.append(bootrow("Genie CSI, 300 err (recomputed)", g3, G3_CSV))
rows.append(bootrow("LS-nn, 300 err (0.25 dB grid)", ls, LSNN_CSV))
for r in abl:
    name = "LS-nn baseline, 300 err" if r["name"] == "baseline" else "LS-nn, " + DESC.get(r["name"], r["name"])
    rows.append([name, "n/a", "n/a", f"{r['shift']:.3f}", f"[{r['lo']:.3f}, {r['hi']:.3f}]",
                 f"{r['drop']:+.3f}", sha12(SUMMARY)])
pd.DataFrame(rows, columns=cols).to_csv(f"{TAB}/results.csv", index=False)
def tex(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
with open(f"{TAB}/results.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{l" + "r" * (len(cols) - 1) + "}\n\\toprule\n")
    f.write(" & ".join(tex(c) for c in cols) + " \\\\\n\\midrule\n")
    for r in rows:
        f.write(" & ".join(tex(x) for x in r) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

print("Wrote", FIG + "/fig1_bler_genie, fig2_shift_forest, fig3_pipeline (png and pdf)")
print("Wrote", TAB + "/results.csv and results.tex")
print("Genie log shift:", glog["shift"], "CI", [glog["lo"], glog["hi"]])

