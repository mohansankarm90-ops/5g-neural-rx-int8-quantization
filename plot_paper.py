# plot_paper.py: figure from the run's CSVs only (no hand-typed numbers)
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLER_CSV = "bler_waterfall_1000.csv"
BER_CSV = "uncoded_ber_92160.csv"
OUT = "ieee_5g_neural_rx_ber_bler.png"
ZERO_BOUND = 0.003827  # Wilson 95% upper bound for 0 errors in 1000 blocks

for f in (BLER_CSV, BER_CSV):
    assert os.path.exists(f), f"missing {f}"
if os.path.exists(OUT):
    os.remove(OUT)

bler = pd.read_csv(BLER_CSV).sort_values("snr_db")
ber = pd.read_csv(BER_CSV).sort_values("snr_db")

plt.rcParams.update({"font.size": 9.5, "font.family": "serif"})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300)

# Panel (a): uncoded BER with Wilson bands
ax1.semilogy(ber["snr_db"], ber["fp32_ber"], "o-", color="#1f77b4", lw=1.8, ms=5.5,
             label="FP32")
ax1.fill_between(ber["snr_db"], ber["fp32_ci_lo"], ber["fp32_ci_hi"], color="#1f77b4", alpha=0.18)
ax1.semilogy(ber["snr_db"], ber["int8_ber"], "s--", color="#d62728", lw=1.8, ms=5.5,
             label="Static INT8 QDQ")
ax1.fill_between(ber["snr_db"], ber["int8_ci_lo"], ber["int8_ci_hi"], color="#d62728", alpha=0.18)
ax1.set_title("(a) Uncoded BER, 92,160 bits per SNR", fontsize=10)
ax1.set_xlabel("SNR (dB)")
ax1.set_ylabel("Bit error rate")
ax1.grid(True, which="both", ls="--", alpha=0.5)
ax1.legend(loc="lower left", fontsize=8.5)

# Panel (b): coded BLER, k>0 curves with bands clipped at the bound; 0/N as open triangles
fp_nz = bler[bler["fp32_errs"] > 0]
fp_zr = bler[bler["fp32_errs"] == 0]
in_nz = bler[bler["int8_errs"] > 0]
in_zr = bler[bler["int8_errs"] == 0]

ax2.semilogy(fp_nz["snr_db"], fp_nz["fp32_bler"], "o-", color="#1f77b4", lw=1.8, ms=5.5,
             label="FP32 (k>0)")
ax2.fill_between(fp_nz["snr_db"], np.maximum(fp_nz["fp32_ci_lo"], ZERO_BOUND),
                 fp_nz["fp32_ci_hi"], color="#1f77b4", alpha=0.18)
ax2.semilogy(in_nz["snr_db"], in_nz["int8_bler"], "s--", color="#d62728", lw=1.8, ms=5.5,
             label="Static INT8 QDQ (k>0)")
ax2.fill_between(in_nz["snr_db"], np.maximum(in_nz["int8_ci_lo"], ZERO_BOUND),
                 in_nz["int8_ci_hi"], color="#d62728", alpha=0.18)
ax2.plot(fp_zr["snr_db"], np.full(len(fp_zr), ZERO_BOUND), "v", color="#1f77b4",
         mfc="none", ms=6.5, mew=1.4, label="FP32 0/1000 (bound)")
ax2.plot(in_zr["snr_db"], np.full(len(in_zr), ZERO_BOUND), "v", color="#d62728",
         mfc="none", ms=6.5, mew=1.4, label="INT8 0/1000 (bound)")
ax2.axhline(0.10, color="gray", ls=":", lw=1.2, label="10% BLER")
ax2.set_title("(b) Coded BLER, genie CSI, 1,000 blocks per SNR", fontsize=10)
ax2.set_xlabel("SNR (dB)")
ax2.set_ylabel("Block error rate")
ax2.set_xlim(-8.3, 0.3)
ax2.set_ylim(1e-3, 1.5)
ax2.grid(True, which="both", ls="--", alpha=0.5)
ax2.legend(loc="upper right", fontsize=7.5)

plt.tight_layout()
plt.savefig(OUT, dpi=300)
plt.close(fig)
print("Wrote", OUT)