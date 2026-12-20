import os, sys, math, re, glob, hashlib, subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PY = sys.executable

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()

REQ = ["precision_points_400err.csv", "precision_points_300err.csv",
       "precision_points_100err_backup.csv", "precision_lsnn_025.csv",
       "p400f_out.txt", "ablate2_summary.txt", "verify_all.py",
       "make_paper_assets.py", "neural_rx.onnx", "neural_rx_static_int8_fixed.onnx"]
missing = [f for f in REQ if not os.path.exists(f)]
if missing:
    print("MISSING:", missing)
    sys.exit(1)
for d in ["figures", "tables", "paper", "reproducibility"]:
    os.makedirs(d, exist_ok=True)

print("== 1. verify_all.py ==")
r = subprocess.run([PY, "verify_all.py"], capture_output=True, text=True)
lines = (r.stdout + r.stderr).splitlines()
print("\n".join([l for l in lines if "SUMMARY" in l or "FAIL" in l][-3:]) or "(no summary line)")

print("== 2. figures 1-3 ==")
subprocess.run([PY, "make_paper_assets.py"], check=True)

print("== 3. convergence on matched grid + figure 4 ==")
def crossing(snr, p, level=0.10):
    for j in range(len(p) - 1):
        a, b = p[j], p[j + 1]
        if a >= level > b and a > 0 and b > 0:
            t = (math.log10(level) - math.log10(a)) / (math.log10(b) - math.log10(a))
            return snr[j] + t * (snr[j + 1] - snr[j])
    return None

def boot(df, B=2000, seed=1):
    snr = df.snr_db.values
    ns = df.n_blocks.values.astype(int)
    pf = df.fp32_errs.values / ns
    pi = df.int8_errs.values / ns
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

grid = [-6.75, -6.5, -6.25, -6.0]
runs = [(100, "precision_points_100err_backup.csv"),
        (300, "precision_points_300err.csv"),
        (400, "precision_points_400err.csv")]
rows = []
for target, path in runs:
    df = pd.read_csv(path)
    df = df[df.snr_db.isin(grid)].sort_values("snr_db")
    cf, ci, sh, lo, hi = boot(df)
    rows.append([target, len(df), round(cf, 3), round(ci, 3), round(sh, 3), round(lo, 3), round(hi, 3)])
conv = pd.DataFrame(rows, columns=["error_target", "n_snr_points", "fp32_10pct_dB", "int8_10pct_dB",
                                   "shift_dB", "ci_lo_dB", "ci_hi_dB"])
conv.to_csv("tables/convergence.csv", index=False)
print(conv.to_string(index=False))

x = conv.error_target.values
s = conv.shift_dB.values
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.errorbar(x, s, yerr=[s - conv.ci_lo_dB.values, conv.ci_hi_dB.values - s], fmt="o-", capsize=4)
ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([str(v) for v in x])
ax.set_xlabel("Block-error target per precision")
ax.set_ylabel("INT8 shift at 10% BLER (dB)")
ax.set_title("Shift estimate vs error target (genie CSI, matched grid)")
ax.grid(True, alpha=0.3)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"figures/fig4_convergence.{ext}", dpi=300)
plt.close(fig)

print("== 4. results table (table environment, verified values) ==")
TABLE = r"""\begin{table}[t]
\centering
\caption{Threshold shift at 10\% BLER. The genie row uses the parametric bootstrap from the 400-error run log. The LS-nn rows use a binomial bootstrap on error counts (2000 resamples) from the 300-error runs. Stage rows give the shift with one group restored to float; the input row removes the input quantizers outright. Drop is the baseline shift minus the restored shift. Source hashes are the first 12 hex digits of SHA-256.}
\label{tab:results}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrlrl}
\toprule
Condition & FP32 10\% (dB) & INT8 10\% (dB) & Shift (dB) & 95\% CI (dB) & Method & Drop (dB) & Source hash \\
\midrule
Genie CSI, 400 err (main) & -6.722 & -6.358 & 0.364 & [0.337, 0.390] & parametric & -- & 373FB9E405BB \\
LS-nn baseline, 300 err (0.25 dB grid) & -6.060 & -5.697 & 0.363 & [0.325, 0.396] & binomial & -- & CBB0A9375E0F \\
LS-nn, inputs unquantized & n/a & n/a & 0.343 & [0.302, 0.377] & binomial & +0.020 & 1130D7337BF9 \\
LS-nn, state\_init float & n/a & n/a & 0.329 & [0.286, 0.362] & binomial & +0.034 & 1130D7337BF9 \\
LS-nn, cgnn\_it float & n/a & n/a & 0.337 & [0.297, 0.371] & binomial & +0.026 & 1130D7337BF9 \\
LS-nn, cgnn\_it\_1 float & n/a & n/a & 0.353 & [0.314, 0.387] & binomial & +0.009 & 1130D7337BF9 \\
\bottomrule
\end{tabular}%
}
\end{table}
"""
open("tables/results.tex", "w", encoding="utf-8").write(TABLE)

print("== 5. LaTeX macros from logs (one source of numbers) ==")
txt = open("p400f_out.txt", encoding="utf-8", errors="ignore").read()
m1 = re.search(r"Point estimates: FP32 (-?[\d.]+) dB \| INT8 (-?[\d.]+) dB \| shift (-?[\d.]+) dB", txt)
m2 = re.search(r"Shift 95% bootstrap interval: \[(-?[\d.]+), (-?[\d.]+)\] dB, half-width ([\d.]+) dB", txt)
if not (m1 and m2):
    print("Could not parse p400f_out.txt")
    sys.exit(1)
pat = re.compile(r"^(\S+)\s+shift (-?[\d.]+) dB\s+CI \[(-?[\d.]+), (-?[\d.]+)\]\s+drop ([+-]?[\d.]+) dB")
summ = {}
for line in open("ablate2_summary.txt", encoding="utf-8"):
    m = pat.search(line)
    if m:
        summ[m.group(1)] = m.groups()[1:]
ls = summ["baseline"]
mac = [
    f"\\newcommand{{\\GenieFP}}{{{m1.group(1)}}}",
    f"\\newcommand{{\\GenieINT}}{{{m1.group(2)}}}",
    f"\\newcommand{{\\GenieShift}}{{{m1.group(3)}}}",
    f"\\newcommand{{\\GenieLo}}{{{m2.group(1)}}}",
    f"\\newcommand{{\\GenieHi}}{{{m2.group(2)}}}",
    f"\\newcommand{{\\GenieHalfWidth}}{{{m2.group(3)}}}",
    f"\\newcommand{{\\LSnnShift}}{{{ls[0]}}}",
    f"\\newcommand{{\\LSnnLo}}{{{ls[1]}}}",
    f"\\newcommand{{\\LSnnHi}}{{{ls[2]}}}",
]
for key, nm in {"inputs": "Inputs", "state_init": "StateInit", "cgnn_it": "CgnnIt", "cgnn_it_1": "CgnnItOne"}.items():
    v = summ[key]
    mac.append(f"\\newcommand{{\\Shift{nm}}}{{{v[0]}}}")
    mac.append(f"\\newcommand{{\\Drop{nm}}}{{{v[3].replace('+', '')}}}")
open("paper/macros.tex", "w", encoding="utf-8").write("\n".join(mac) + "\n")

print("== 6. bibliography (verified entries only) ==")
BIB = r"""@misc{sionna,
  author = {Hoydis, Jakob and Cammerer, Sebastian and A{\"i}t Aoudia, Fay{\c c}al and Vem, Avinash and Binder, Nikolaus and Marcus, Guillermo and Keller, Alexander},
  title = {Sionna: An Open-Source Library for Next-Generation Physical Layer Research},
  year = {2022}, eprint = {2203.11854}, archivePrefix = {arXiv}, doi = {10.48550/arXiv.2203.11854}
}
@misc{nrx2023,
  author = {Cammerer, Sebastian and A{\"i}t Aoudia, Fay{\c c}al and Hoydis, Jakob and Oeldemann, Andreas and Roessler, Andreas and Mayer, Timo and Keller, Alexander},
  title = {A Neural Receiver for 5G NR Multi-user MIMO},
  year = {2023}, eprint = {2312.02601}, archivePrefix = {arXiv}
}
@misc{nrx2024realtime,
  author = {Wiesmayr, Reinhard and Cammerer, Sebastian and A{\"i}t Aoudia, Fay{\c c}al and Hoydis, Jakob and Zakrzewski, Jakub and Keller, Alexander},
  title = {Design of a Standard-Compliant Real-Time Neural Receiver for 5G NR},
  year = {2024}, eprint = {2409.02912}, archivePrefix = {arXiv}
}
@misc{nvlabs_neural_rx,
  author = {Cammerer, Sebastian and Wiesmayr, Reinhard and A{\"i}t Aoudia, Fay{\c c}al and Hoydis, Jakob and Koivisto, Tommi and Zakrzewski, Jakub and Xu, Ruqing and Morkisz, Pawel and Dick, Chris and Keller, Alexander},
  title = {Real-time 5G NR Multi-user MIMO Receivers},
  year = {2024}, howpublished = {\url{https://github.com/NVlabs/neural_rx}}
}
@misc{nvidia_aerial_nrx,
  author = {{NVIDIA}},
  title = {Using pyAerial to evaluate a PUSCH neural receiver (Aerial CUDA-Accelerated RAN documentation)},
  year = {2024}, howpublished = {\url{https://docs.nvidia.com/aerial/archive/cuda-accelerated-ran/24-2.1/content/notebooks/example_neural_receiver.html}}
}
@misc{yella2025ptq,
  author = {Yellapragada, SaiKrishna Saketh and Ollila, Esa and Costa, M{\'a}rio},
  title = {Efficient Deep Neural Receiver with Post-Training Quantization},
  year = {2025}, eprint = {2508.06275}, archivePrefix = {arXiv}
}
@misc{yella2025qat,
  author = {Yellapragada, SaiKrishna Saketh and Ollila, Esa and Costa, M{\'a}rio},
  title = {Efficient Quantization-Aware Neural Receivers: Beyond Post-Training Quantization},
  year = {2025}, eprint = {2509.13786}, archivePrefix = {arXiv}
}
"""
open("paper/refs.bib", "w", encoding="utf-8").write(BIB)

print("== 7. Methods additions (model interface, grids, decoder) ==")
METHODS = r"""\subsection{Model interface and simulation settings}
The released receiver takes a received slot with real and imaginary parts of shape $48 \times 12 \times 4$ (active subcarriers, OFDM symbols, receive antennas), and a channel estimate of shape $72 \times 1 \times 4$ in which the 48 active subcarriers occupy rows 12 to 59 and the remaining rows are zero. The DMRS subcarrier positions $[0, 2, 4, 6, 8, 10]$ are indices within a physical resource block, following the NVIDIA neural-receiver example \cite{nvidia_aerial_nrx}. The DMRS OFDM symbol positions are $[2, 6, 9]$. The receiver output is per-bit log-likelihood ratios. Decoding uses \texttt{LDPC5GDecoder} with \texttt{hard\_out=True} and \texttt{num\_iter=20}.

The released model is used as provided. Its training data and procedure are not part of this study and are described in the NVIDIA release \cite{nvlabs_neural_rx,nrx2023}.

Each result uses its own SNR grid: the genie-CSI main result uses four points from $-6.75$ to $-6.0$\,dB; the 300-error genie run and the LS-nn sweep use seven and six points, respectively, from $-7.0$ to $-5.5$\,dB. The convergence study (Fig.~\ref{fig:convergence}) recomputes all three error targets on the same four-point grid.
"""
open("paper/methods_extra.tex", "w", encoding="utf-8").write(METHODS)

print("== 8. full SHA-256 manifest ==")
patterns = ["precision_points_*.csv", "precision_lsnn_025.csv", "estimator_lsnn_3000.csv",
            "ablate_inputs_lsnn.csv", "abl2_*_lsnn.csv", "ablate2_summary.txt",
            "p400f_out.txt", "p300_out.txt", "neural_rx.onnx", "neural_rx_static_int8_fixed.onnx",
            "figures/*.png", "figures/*.pdf", "tables/*.csv", "tables/*.tex", "paper/macros.tex"]
files = sorted({f for p in patterns for f in glob.glob(p)})
with open("reproducibility/MANIFEST_SHA256.txt", "w", encoding="utf-8") as f:
    f.write("# CSV, log and ONNX hashes are the reproducibility anchors.\n")
    f.write("# PNG and PDF hashes can change between runs (matplotlib embeds metadata).\n")
    for p in files:
        f.write(f"{sha(p)}  {p}\n")
print(f"{len(files)} files hashed -> reproducibility/MANIFEST_SHA256.txt")

print("\n== DONE ==")
print("Genie main: shift", m1.group(3), "CI [", m2.group(1), ",", m2.group(2), "]")
print("LS-nn baseline: shift", ls[0], "CI [", ls[1], ",", ls[2], "]")
print("Convergence shifts:", conv.shift_dB.tolist())
print("Upload to Overleaf: paper/macros.tex, paper/refs.bib, paper/methods_extra.tex,")
print("  tables/results.tex, tables/convergence.csv, figures/*.pdf, and the template.")
