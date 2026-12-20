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
  <sub><strong>Live loop:</strong> Round chibi RF engineer &amp; verification checker (fades &amp; swaps in-place on GitHub). For roaming viewport motion, see <a href="docs/index.html"><code>docs/index.html</code></a> when GitHub Pages is enabled.</sub>
</p>

## What This Project Is (In Plain English)

Modern 5G base stations can use a **neural receiver**—one AI model that reads a received wireless slot and outputs soft bit scores (LLRs) for decoding. Shrinking that model from **FP32** (full 32-bit floats) to **INT8** (static quantise-dequantise / QDQ ONNX graph) cuts file size by **39.6%** (`400,704` bytes vs. `663,830` bytes) without retraining, but it can slightly hurt reception quality.

This repository measures that trade-off carefully: **how much extra signal-to-noise ratio (SNR) does INT8 need to hit a 10% block error rate (BLER)?** The answer across both channel-estimation setups is about **0.36 dB**, and restoring any single processing stage back to floating point only trims `0.009–0.034 dB`—so no single layer is solely responsible.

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
  <summary><strong>Quick 60-Second Glossary for Beginners (click to expand)</strong></summary>
  <br/>

  - **5G NR &amp; PUSCH:** The 5G uplink data channel carrying bits from a device to the base station.
  - **BLER (Block Error Rate):** How often a whole transmitted block still has errors after decoding (10% BLER is the reference target here).
  - **SNR shift (dB):** Extra signal power INT8 needs over FP32 to reach the same 10% BLER.
  - **INT8 QDQ:** Static quantise-dequantise ONNX graph (`123` QuantizeLinear and `165` DequantizeLinear nodes, no integer kernels).
  - **Paired seeds &amp; gates:** FP32 and INT8 see identical noise per batch; Gate 1 checks for a real bit-wise change, and Gate 2 checks that output drift stays within `0.5x–2x` of the `0.23` baseline.

</details>

---

## Project Requirements

* **Python environment:** Python 3.10+ with a virtual environment (`.venv`), plus `numpy`, `matplotlib`, `onnxruntime`, and `pillow`.
* **Repository data &amp; models:** `neural_rx.onnx` (FP32) and the static INT8 QDQ graph, `tables/` outputs, and `reproducibility/MANIFEST_SHA256.txt`.
* **Visual &amp; demo assets:** `figures/chibi_rx.gif`, `figures/chibi_rx.png`, `figures/chibi_check.png`, `make_chibi_gif.py`, `docs/index.html`, and the six `fig_*.png` / `fig_*.pdf` files.
* **LaTeX / Overleaf build (optional):** `pdflatex` (TeX Live or MiKTeX), `refs.bib`, and the **Acta Polytechnica** class file (`actapoly.cls`) in the project or search path.

---

## Visual Overview (Plots, Flowcharts &amp; Mind Maps)

| Visual | Preview | What It Shows |
| :--- | :---: | :--- |
| Study mind map | `<img src="figures/fig_mindmap.png" width="220" alt="Study mind map" />` | Connects the 0.36 dB question, method, results, gates, limits, and hashes. |
| Pipeline flowchart | `<img src="figures/fig3_pipeline.png" width="220" alt="Pipeline flowchart" />` | End-to-end flow: channel, transmitter, channel estimate, neural RX, LDPC decoder, adaptive stop, and crossing estimate. |
| Validation gates diagram | `<img src="figures/fig_gates.png" width="220" alt="Validation gates" />` | Gate 1 (bit-wise diff vs. INT8) and Gate 2 (MAD within `0.5x–2x` of `0.23` vs. FP32). |
| Genie BLER plot | `<img src="figures/fig1_bler_genie.png" width="220" alt="Genie BLER curves" />` | 10% crossings (`-6.722` vs. `-6.358` dB; `-6.0` dB FP32 hit the 25,000-block cap at 186 errors). |
| Stage ablation forest plot | `<img src="figures/fig2_shift_forest.png" width="220" alt="Stage ablation forest" />` | Single-stage float restorations overlapping the baseline confidence interval. |
| Convergence plot | `<img src="figures/fig4_convergence.png" width="220" alt="Convergence plot" />` | 100-, 300-, and 400-error targets tightening intervals (`0.357–0.375` dB). |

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

* Single-core CPU median slot time in one local 1,000-run test was `4.97 ms` (INT8) vs. `5.52 ms` (FP32).
* Readout layers were not separately measured because weight-only edits reproduced INT8 outputs identically.

---

## Simulation &amp; Reproducibility

* **Link &amp; decoder:** 1 x 4 SIMO Rayleigh block fading + AWGN, QPSK, 48 active subcarriers (4 RBs), 12 OFDM symbols, pilots at `2, 6, 9`, hand-built LDPC `(192, 768)` rate 1/4 (20 sum-product iterations).
* **Regression &amp; gates:** Paired seeds per batch (`-6.5` dB, seed `1000`: 42 FP32 vs. 142 INT8 errors); Gate 1 requires a bit-wise difference from INT8, and Gate 2 requires MAD within `0.5x–2x` of `0.23` (rejecting an earlier un-clamped edit at `3.87`).
* **Run locally:**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install numpy matplotlib onnxruntime pillow
  python figure_extras.py
  python make_chibi_gif.py
  sha256sum -c reproducibility/MANIFEST_SHA256.txt
  ```

---

## Limitations, Provenance &amp; Citation

* **Scope:** Single released receiver, QPSK, 1 x 4 SIMO, hand-built LDPC code, approximate bootstrap CIs, single-host CPU timing, and no redistributed training datasets.
* **Author &amp; license:** MohanaSankar M (`mohanasankar.official@gmail.com`) · Preprint materials under **CC-BY-4.0** · AI-assisted editing verified by the author · Verify NVIDIA 6G Developer Program terms before redistributing ONNX files · Release `v1.0-preprint` (`f0b200b`); add Zenodo DOI once published.
