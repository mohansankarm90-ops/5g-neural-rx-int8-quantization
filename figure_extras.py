import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse

os.makedirs("figures", exist_ok=True)

def box(ax, x, y, w, h, text, fc="#eef3fb"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=fc, ec="#334"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)

def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.1))

# Figure A: validation gates
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
box(ax, 0.2, 4.6, 2.6, 1.0, "Edited INT8 graph\n(one stage restored)")
box(ax, 3.6, 4.6, 2.8, 1.0, "Gate 1: outputs differ\nbit-wise from INT8 baseline?")
box(ax, 7.2, 4.6, 2.6, 1.0, "Gate 2: mean |ablated - FP32|\nwithin 0.5 to 2 x 0.23 ?")
box(ax, 7.2, 2.4, 2.6, 1.0, "Adaptive sweep\n(300 or 400 errors)")
box(ax, 7.2, 0.4, 2.6, 1.0, "Report shift and CI")
box(ax, 3.6, 2.4, 2.8, 1.0, "Not reported\n(graph rejected)", fc="#fbe9e7")
arrow(ax, 2.8, 5.1, 3.6, 5.1)
arrow(ax, 6.4, 5.1, 7.2, 5.1)
arrow(ax, 8.5, 4.6, 8.5, 3.4)
arrow(ax, 8.5, 2.4, 8.5, 1.4)
arrow(ax, 5.0, 4.6, 5.0, 3.4)
arrow(ax, 7.6, 4.6, 6.4, 3.2)
ax.text(5.1, 3.85, "no", fontsize=7)
ax.text(8.6, 3.9, "yes", fontsize=7)
ax.text(6.9, 3.85, "no", fontsize=7)
for ext in ("png", "pdf"):
    fig.savefig(f"figures/fig_gates.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure B: mind map
fig, ax = plt.subplots(figsize=(8, 5))
ax.set_xlim(0, 10); ax.set_ylim(0, 6.6); ax.axis("off")
ax.add_patch(Ellipse((5, 3.3), 2.6, 1.2, fc="#dfe9f7", ec="#334"))
ax.text(5, 3.3, "INT8 PTQ\nthreshold shift", ha="center", va="center", fontsize=9, weight="bold")
branches = [
    (1.6, 5.4, "Question", "0.36 dB at 10% BLER?"),
    (5.0, 5.9, "Method", "adaptive stop, paired seeds,\nlog-linear crossing, bootstrap"),
    (8.4, 5.4, "Results", "0.364 dB genie\n0.363 dB LS-nn"),
    (1.6, 1.1, "Validation", "regression 42 / 142\ntwo ablation gates"),
    (5.0, 0.4, "Limitations", "one model, QPSK,\none code rate"),
    (8.4, 1.1, "Reproducibility", "CSVs, logs, ONNX\nSHA-256 manifest"),
]
for x, y, title, sub in branches:
    ax.plot([5, x], [3.3, y], color="#667", lw=1)
    ax.add_patch(FancyBboxPatch((x - 1.2, y - 0.4), 2.4, 0.8, boxstyle="round,pad=0.03", fc="#f4f4f4", ec="#556"))
    ax.text(x, y + 0.14, title, ha="center", va="center", fontsize=8, weight="bold")
    ax.text(x, y - 0.16, sub, ha="center", va="center", fontsize=6.5)
for ext in ("png", "pdf"):
    fig.savefig(f"figures/fig_mindmap.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Wrote figures/fig_gates and figures/fig_mindmap (png and pdf)")