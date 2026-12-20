# INT8 Post-Training Quantisation of a 5G NR Neural Receiver (~0.36 dB Shift)

[![GitHub Release](https://img.shields.io/badge/release-v1.0--preprint-blue)](https://github.com/mohansankarm90-ops/5g-neural-rx-int8-quantization/releases/tag/v1.0-preprint)
[![License: CC-BY-4.0](https://img.shields.io/badge/License-CC--BY--4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

<p align="center">
  <img src="https://img.shields.io/badge/10%25%20BLER%20Shift-~0.36%20dB-2563eb?style=flat-square" alt="10% BLER Shift ~0.36 dB" />
  <img src="https://img.shields.io/badge/FP32%20%E2%86%92%20INT8%20QDQ-39.6%25%20smaller-0d9488?style=flat-square" alt="39.6% smaller INT8 QDQ" />
  <img src="https://img.shields.io/badge/Bootstrap%20CIs-2%2C000%20resamples-4f46e5?style=flat-square" alt="2,000 bootstrap resamples" />
  <img src="https://img.shields.io/badge/Reproducibility-SHA--256%20manifest-475569?style=flat-square" alt="SHA-256 manifest" />
</p>

<p align="left">
  <img src="figures/chibi_rx.gif" width="76" alt="Animated round chibi mascots" />
  <sub><strong>Live loop:</strong> Round chibi RF engineer &amp; verification checker (fades &amp; swaps in-place on GitHub). For roaming viewport motion, see <a href="docs/index.html"><code>docs/index.html</code></a> via GitHub Pages.</sub>
</p>

This repository holds the code, verification scripts, tables, figures, checksums, and preprint source files for evaluating how static **INT8 post-training quantisation (PTQ)** affects the 10% block error rate (BLER) threshold of a released **5G NR neural PUSCH receiver**.

<table>
  <tr>
    <td width="50%">
      <strong>Channel Estimator Effect</strong><br/>
      <sub>Genie CSI vs. LS-nn shifts both curves by ~0.66 dB, while the INT8 shift stays ~0.36 dB (<code>0.364</code> vs. <code>0.363 dB</code>).</sub>
    </td>
    <td width="50%">
      <strong>Single-Stage Ablations</strong><br/>
      <sub>Restoring one stage at a time trims <code>0.009–0.034 dB</code>; every interval overlaps the baseline—no single component accounts for the shift.</sub>
    </td>
  </tr>
</table>

<details>
  <summary><strong>Quick 60-Second Mental Model (click to expand)</strong></summary>
  <br/>

  - **Blue (Signal):** Higher SNR = cleaner radio link.
  - **Teal (Compression):** INT8 PTQ shrinks the ONNX graph by 39.6% without retraining.
  - **Slate (Guardrails):** Paired seeds + Gate 1/2 checks stop broken or no-op edits.

</details>

---

## Project Requirements

### Software & Runtime
* **Python:** Python 3.10+ with a virtual environment (`.venv`).
* **Python packages:** `numpy`, `matplotlib`, `onnxruntime`, and `pillow` (for `make_chibi_gif.py` and figure scripts; install via `requirements.txt` if present).
* **LaTeX (for `main.tex`):** A `pdflatex` distribution (e.g., TeX Live or MiKTeX) plus the **Acta Polytechnica** class file (`actapoly.cls`) and `refs.bib` in the build/search path.
* **Checksum verification:** `sha256sum` (Linux/macOS/Git Bash) or PowerShell `Get-FileHash`.

### Required Repository Assets
* **ONNX models:** `neural_rx.onnx` (FP32) and the static INT8 QDQ graph (`400,704` bytes vs. `663,830` bytes FP32; 123 `QuantizeLinear` and 165 `DequantizeLinear` nodes).
* **Data & manifests:** `tables/` CSV/TeX outputs and `reproducibility/MANIFEST_SHA256.txt`.
* **Chibi & demo files:** `figures/chibi_rx.png`, `figures/chibi_check.png`, `figures/chibi_rx.gif`, `make_chibi_gif.py`, and `docs/index.html`.

---

## Plain-English Primer

* **5G NR & PUSCH:** The Physical Uplink Shared Channel carries uplink data from a device to the base station.
* **Neural receiver:** A single network taking a received slot (plus channel/pilot metadata) and producing soft bit scores (LLRs) for decoding.
* **10% BLER shift:** Extra SNR (in dB) needed by INT8 relative to FP32 to reach 10% block error rate.
* **INT8 QDQ:** Static quantise-dequantise ONNX graph with floating-point execution between quantisation boundaries.

---

## Visual Overview

| Figure | Preview | What to spot |
| :--- | :---: | :--- |
| Study mind map | `<img src="figures/fig_mindmap.png" width="220" alt="Study mind map" />` | Links question, method, results, gates, limitations, and hashes. |
| Pipeline flowchart | `<img src="figures/fig3_pipeline.png" width="220" alt="Pipeline flowchart" />` | Paired seeds, adaptive stopping, decoding, and crossing estimation. |
| Validation gates | `<img src="figures/fig_gates.png" width="220" alt="Validation gates" />` | Gate 1 (bit-wise diff vs. INT8) and Gate 2 (MAD within `0.5x–2x` of `0.23`). |
| Genie BLER curves | `<img src="figures/fig1_bler_genie.png" width="220" alt="Genie BLER curves" />` | 10% crossings (`-6.722` vs. `-6.358` dB; `-6.0` dB FP32 hit 25,000-block cap at 186 errors). |
| Stage ablation forest | `<img src="figures/fig2_shift_forest.png" width="220" alt="Stage ablation forest" />` | Single-stage restorations overlap the baseline interval. |
| Convergence | `<img src="figures/fig4_convergence.png" width="220" alt="Convergence plot" />` | 100-, 300-, and 400-error targets tighten intervals (`0.357–0.375` dB). |

---

## Headline Findings

| Condition | FP32 @ 10% | INT8 @ 10% | Shift (dB) | 95% Interval (dB) | Method |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Genie CSI (400 errors, log-linear) | -6.722 dB | -6.358 dB | **0.364** | 0.337 to 0.390 | parametric bootstrap |
| LS-nn (300 errors, log-linear) | -6.060 dB | -5.697 dB | **0.363** | 0.325 to 0.396 | binomial bootstrap (2,000) |
| LS-nn (300 errors, linear interp.) | -6.046 dB | -5.680 dB | **0.367** | — | linear crossing check |

### Single-Stage Ablations (LS-nn, 300 Errors)

| Edit | Shift (dB) | 95% CI (dB) | Drop vs. Baseline (dB) |
| :--- | :---: | :---: | :---: |
| Inputs unquantised (removed) | 0.343 | 0.302 to 0.377 | +0.020 |
| `state_init` restored to float | 0.329 | 0.286 to 0.362 | +0.034 |
| `cgnn_it` restored to float | 0.337 | 0.297 to 0.371 | +0.026 |
| `cgnn_it_1` restored to float | 0.353 | 0.314 to 0.387 | +0.009 |

* Every restored-stage interval overlaps the LS-nn baseline interval (`0.325` to `0.396` dB); readout layers were not measured because weight-only edits reproduced INT8 outputs identically.
* Between the 100-error (`0.375` dB) and 400-error (`0.364` dB) genie targets on the matched four-point grid, the shift changes by `0.011` dB (interval width narrows from `0.091` to `0.054` dB).
* Single-core CPU median slot time in one local 1,000-run test was `4.97 ms` (INT8) vs. `5.52 ms` (FP32).

---

## Simulation & Reproducibility

* **Link & decoder:** $1 \times 4$ SIMO Rayleigh block fading + AWGN, QPSK, 48 active subcarriers (4 RBs), 12 OFDM symbols, pilots at `2, 6, 9`, hand-built LDPC $(192, 768)$ rate-$1/4$ (20 sum-product iterations).
* **Paired comparison & gates:** Shared seeds per batch (regression check at `-6.5` dB, seed `1000`: 42 FP32 vs. 142 INT8 errors); Gate 1 requires bit-wise difference from INT8, and Gate 2 requires MAD within `0.5x–2x` of the `0.23` baseline (discarding a prior un-clamped activation edit at `3.87`).
* **Commands:**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install numpy matplotlib onnxruntime pillow
  python figure_extras.py
  python make_chibi_gif.py
  sha256sum -c reproducibility/MANIFEST_SHA256.txt
  ```

---

## Limitations, Provenance & Citation

* **Scope:** Single released receiver, QPSK, $1 \times 4$ SIMO, hand-built LDPC code, approximate bootstrap CIs (not modeling adaptive stopping or SNR grid spacing), single-host CPU timing, and no redistributed training datasets.
* **Author & license:** MohanaSankar M (`mohanasankar.official@gmail.com`) · Preprint materials under **CC-BY-4.0** · AI-assisted editing verified by the author · Verify NVIDIA 6G Developer Program terms before redistributing ONNX files · Release `v1.0-preprint` (`f0b200b`); add Zenodo DOI once published.
