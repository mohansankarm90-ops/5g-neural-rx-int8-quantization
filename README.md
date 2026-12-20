# INT8 Post-Training Quantisation of a 5G NR Neural Receiver (~0.36 dB Shift)

[![GitHub Release](https://img.shields.io/badge/release-v1.0--preprint-blue)](https://github.com/mohansankarm90-ops/5g-neural-rx-int8-quantization/releases/tag/v1.0-preprint)
[![License: CC-BY-4.0](https://img.shields.io/badge/License-CC--BY--4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

<p align="center">
  <img src="https://img.shields.io/badge/10%25%20BLER%20Shift-~0.36%20dB-2563eb?style=flat-square" alt="10% BLER Shift ~0.36 dB" />
  <img src="https://img.shields.io/badge/FP32%20%E2%86%92%20INT8%20QDQ-39.6%25%20smaller-0d9488?style=flat-square" alt="39.6% smaller INT8 QDQ" />
  <img src="https://img.shields.io/badge/Bootstrap%20CIs-2%2C000%20resamples-4f46e5?style=flat-square" alt="2,000 bootstrap resamples" />
  <img src="https://img.shields.io/badge/Reproducibility-SHA--256%20manifest-475569?style=flat-square" alt="SHA-256 manifest" />
</p>

<!-- Small inline SVG chibi mascot (renders in local/docs viewers; GitHub sanitizes inline SVG in READMEs) -->
<p align="center">
  <svg width="96" height="96" viewBox="0 0 96 96" role="img" aria-label="Chibi 5G engineer mascot">
    <circle cx="48" cy="52" r="30" fill="#eef3fb" stroke="#2563eb" stroke-width="2.5"/>
    <path d="M24 44 C24 22, 72 22, 72 44" fill="none" stroke="#0d9488" stroke-width="4" stroke-linecap="round"/>
    <rect x="16" y="40" width="9" height="18" rx="4" fill="#2563eb"/>
    <rect x="71" y="40" width="9" height="18" rx="4" fill="#2563eb"/>
    <circle cx="38" cy="52" r="4" fill="#1e293b"/>
    <circle cx="58" cy="52" r="4" fill="#1e293b"/>
    <circle cx="36.5" cy="50.5" r="1.4" fill="#ffffff"/>
    <circle cx="56.5" cy="50.5" r="1.4" fill="#ffffff"/>
    <path d="M42 62 Q48 67 54 62" fill="none" stroke="#1e293b" stroke-width="2.5" stroke-linecap="round"/>
    <ellipse cx="30" cy="59" rx="4" ry="2.2" fill="#93c5fd" opacity="0.7"/>
    <ellipse cx="66" cy="59" rx="4" ry="2.2" fill="#5eead4" opacity="0.7"/>
  </svg>
</p>

This repository holds the code, verification scripts, tables, figures, checksums, and preprint source files for evaluating how **INT8 post-training quantisation (PTQ)** affects a **5G NR neural PUSCH receiver**.

If you do not have a background in wireless engineering or neural-network quantisation, start with the **Plain-English Primer** below before diving into the plots and tables.

<table>
  <tr>
    <td width="50%">
      <strong>Channel Estimator Effect</strong><br/>
      <sub>Genie CSI vs. LS-nn shifts both curves by ~0.66 dB, while the INT8 penalty stays ~0.36 dB (<code>0.364</code> vs. <code>0.363 dB</code>).</sub>
    </td>
    <td width="50%">
      <strong>Single-Stage Ablations</strong><br/>
      <sub>Restoring one stage at a time trims <code>0.009–0.034 dB</code>; all intervals overlap the baseline—no single block explains it all.</sub>
    </td>
  </tr>
</table>

<details>
  <summary><strong>Quick 60-Second Mental Model (click to expand)</strong></summary>
  <br/>

  - **Blue (Signal):** Higher SNR = cleaner radio link.
  - **Teal (Compression):** INT8 PTQ shrinks the ONNX graph without retraining.
  - **Slate (Guardrails):** Paired seeds + Gate 1/2 checks stop false wins.

</details>

---

## Plain-English Primer (No Prior Basics Needed)

* **5G NR & PUSCH:** In 5G, the **Physical Uplink Shared Channel (PUSCH)** carries data from a user device back to a base station.
* **Neural receiver:** Instead of separate classical blocks for channel estimation, equalisation, and demapping, a **neural receiver** uses a trained neural network to process a slot of radio data and output soft bit confidences (**log-likelihood ratios, or LLRs**) for an error-correcting decoder.
* **SNR & BLER:**
  * **SNR (Signal-to-Noise Ratio, in dB)** measures how strong the signal is compared to background noise. Higher SNR means an easier link.
  * **BLER (Block Error Rate)** is the fraction of data blocks that still fail decoding. **10% BLER** is a common reference operating point.
* **FP32 vs. INT8 PTQ:**
  * **FP32** stores weights and activations as 32-bit floating-point numbers (high precision, larger footprint).
  * **INT8 post-training quantisation (PTQ)** converts a trained model to 8-bit integer representations *without* retraining it, reducing storage and potentially latency at the cost of rounding error.
* **Threshold shift (~0.36 dB):** If the INT8 model needs **0.364 dB** more SNR than FP32 to hit 10% BLER, the link needs roughly **0.36 dB** of extra margin to preserve the same reliability.

---

## Visual Overview & What Each Image Shows

### 1. End-to-End Pipeline Flowchart
<img src="figures/fig3_pipeline.png" alt="End-to-end evaluation pipeline" width="88%" />

* **What it shows:** How a simulated 5G NR slot travels from channel generation and pilot/CSI handling through FP32 and INT8 ONNX inference, LDPC decoding, adaptive error-target stopping, and bootstrap threshold-shift estimation.

### 2. BLER vs. SNR Under Genie CSI
<img src="figures/fig1_bler_genie.png" alt="BLER vs SNR under genie CSI" width="88%" />

* **What it shows:** Block error rate curves (with Wilson intervals) for FP32 and INT8 under genie channel state information (CSI), with markers at the **10% BLER** crossings (`-6.722 dB` vs. `-6.358 dB`, a **0.364 dB** shift).

### 3. Threshold Shifts & Stage-Ablation Forest Plot
<img src="figures/fig2_shift_forest.png" alt="Threshold shifts and stage ablations" width="88%" />

* **What it shows:** Point estimates and 95% intervals for the baseline shifts alongside single-stage restorations (input quantisers, state initialisation, and message-passing iterations). Every restored interval overlaps the baseline, indicating no single stage accounts for the full penalty.

### 4. Shift Convergence Across Error Targets
<img src="figures/fig4_convergence.png" alt="Shift convergence across error targets" width="88%" />

* **What it shows:** How the estimated INT8-vs.-FP32 threshold shift behaves on the matched four-point genie grid at 100-, 300-, and 400-error stopping targets (`0.357` to `0.375 dB`), illustrating narrower uncertainty intervals as error counts rise.

### 5. Stage-Ablation Validation Gates Flowchart
<img src="figures/fig_gates.png" alt="Stage-ablation validation gates" width="88%" />

* **What it shows:** The two-gate quality check applied before any edited ONNX graph is reported: **Gate 1** verifies the output differs bit-wise from untouched INT8, and **Gate 2** verifies the mean absolute difference vs. FP32 stays within `0.5x` to `2x` of the `0.23` baseline.

### 6. Study Mind Map
<img src="figures/fig_mindmap.png" alt="Study mind map" width="88%" />

* **What it shows:** A high-level map linking the core research question, evaluation methodology, headline metrics, stage ablations, limitations, and reproducibility anchors.

---

## Headline Findings

| Condition | FP32 10% BLER | INT8 10% BLER | Shift (dB) | 95% Interval (dB) |
| :--- | :---: | :---: | :---: | :---: |
| Genie CSI (400 errors, log-linear) | -6.722 dB | -6.358 dB | **0.364** | 0.337 to 0.390 |
| LS-nn (300 errors, log-linear) | -6.060 dB | -5.697 dB | **0.363** | 0.325 to 0.396 |
| LS-nn (300 errors, linear interp.) | -6.046 dB | -5.680 dB | **0.367** | — |

### Key Takeaways
* **Estimator shifts the curve, not the gap:** Switching from genie CSI to least-squares with nearest-neighbour interpolation (LS-nn) moves both curves by about **0.66 dB**, while the INT8-vs.-FP32 gap stays near **0.36 dB**.
* **Distributed penalty:** Restoring one stage at a time reduces the shift by **0.009 to 0.034 dB** (`0.343`, `0.329`, `0.337`, and `0.353 dB`), with stage interactions still open.
* **Compactness & CPU timing:** The static INT8 QDQ graph is **39.6% smaller** (`400,704` bytes vs. `663,830` bytes) and measured **4.97 ms** median single-core CPU slot time vs. **5.52 ms** for FP32 in one local benchmark.

---

## How the Evaluation Works

1. **Link setup:** Single-user $1 \times 4$ SIMO over Rayleigh block fading + AWGN, QPSK, 48 active subcarriers (4 RBs), 12 OFDM symbols, pilots at symbols `2, 6, 9`, and a hand-built LDPC $(192, 768)$ rate-$1/4$ decoder (20 sum-product iterations).
2. **Paired seeds:** FP32 and INT8 share channel and noise seeds per batch so differences reflect quantisation rather than sampling variance.
3. **Adaptive stopping & bootstraps:** Batches of 1,000 blocks run until the error target or block cap (25,000 blocks) is reached; 10% BLER crossings are interpolated in $\log_{10}(\text{BLER})$ and summarised with 2,000-resample bootstrap intervals.
4. **Validation gates:** Edited graphs must pass Gate 1 (bit-wise difference from INT8) and Gate 2 (MAD within `0.5x`–`2x` of `0.23` vs. FP32) before reporting.

---

## Repository Layout

* `paper/` & `main.tex`: Preprint manuscript and LaTeX macros.
* `tables/`: `results.csv`, `convergence.csv`, and `results.tex`.
* `figures/`: Plots, flowcharts, and mind map in PNG and PDF formats.
* `reproducibility/`: `MANIFEST_SHA256.txt` for verifying key artifacts.
* Scripts & ONNX files: Experiment, ablation, and verification scripts alongside `neural_rx.onnx` (FP32) and `neural_rx_static_int8_fixed.onnx` (INT8 QDQ).

---

## Reproducing Figures & Checksums

```bash
python -m venv .venv
# Activate .venv (Windows: .venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt  # if present; otherwise install numpy, matplotlib, onnxruntime
python figure_extras.py
sha256sum -c reproducibility/MANIFEST_SHA256.txt
```

---

## Limitations & Scope

* **Single model & link:** Covers one released receiver, QPSK, one geometry, and a hand-built LDPC code rather than native transport blocks.
* **Approximate intervals & local timing:** Bootstrap intervals do not model adaptive stopping or SNR-grid spacing, and CPU latency reflects one single-thread measurement rather than GPU or edge-hardware claims.
* **Provenance check:** No training datasets are redistributed; verify any NVIDIA 6G Developer Program terms before redistributing ONNX artifacts.

---

## Provenance, Licensing & Citation

* **Author:** MohanaSankar M (`mohanasankar.official@gmail.com`) — independent research without external funding.
* **AI assistance:** LLMs assisted with prose editing, LaTeX formatting, and drafting checks; all runs, scripts, analyses, and claims were verified by the author.
* **License:** Preprint materials under **CC-BY-4.0** (see `LICENSE` for code terms).
* **Release:** `v1.0-preprint` (commit `f0b200b`) on [GitHub](https://github.com/mohansankarm90-ops/5g-neural-rx-int8-quantization/releases/tag/v1.0-preprint). Add your Zenodo DOI here once published.
