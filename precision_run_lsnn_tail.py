import os, csv
import numpy as np, torch
import onnxruntime as ort
import sionna.phy as phy
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter
from sionna.phy.channel import RayleighBlockFading, OFDMChannel
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mapping import Mapper
from sionna.phy.ofdm import LSChannelEstimator

os.chdir(r"C:\Users\mohan\qrepro")
SEED = 1000
N = 500
SNRS = [-8.0, -7.0, -6.0, -5.0, -4.0, -3.0]

def to_np(t):
    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)

cfg = PUSCHConfig()
cfg.carrier.n_size_grid = 4
cfg.carrier.subcarrier_spacing = 30
cfg.num_antenna_ports = 1
cfg.num_layers = 1
cfg.n_size_bwp = 4
cfg.symbol_allocation = [0, 12]
cfg.dmrs.dmrs_port_set = [0]
cfg.dmrs.config_type = 1
cfg.dmrs.length = 1
cfg.dmrs.additional_position = 2
cfg.tb.mcs_index = 2
tx = PUSCHTransmitter(cfg, output_domain="freq")
ofdm = OFDMChannel(RayleighBlockFading(1, 4, 1, 1), tx.resource_grid,
                   add_awgn=True, normalize_channel=True, return_channel=True)
enc = LDPC5GEncoder(192, 768)
dec = LDPC5GDecoder(enc, hard_out=True, num_iter=20)
qam = Mapper("qam", 2)

ESTIMATORS = {}
for label, kw in [
    ("LS nn", dict(interpolation_type="nn")),
    ("LS lin_time_avg", dict(interpolation_type="lin_time_avg")),
    ("LS lin", dict(interpolation_type="lin")),
]:
    try:
        ESTIMATORS[label] = LSChannelEstimator(tx.resource_grid, **kw)
    except Exception as e:
        print(f"estimator {label} unavailable: {str(e)[:80]}")

pm = np.squeeze(to_np(tx.resource_grid.pilot_pattern.mask)).astype(bool)
data_pos = [(s, k) for s in range(12) for k in range(48) if not pm[s, k]][:384]
ROWS = np.array([s for s, _ in data_pos])
COLS = np.array([k for _, k in data_pos])
MASK = np.zeros((12, 48), dtype=bool)
MASK[ROWS, COLS] = True
DMRS_OFDM = [2, 6, 9]
DMRS_SC = [0, 2, 4, 6, 8, 10]

sess = {"FP32": ort.InferenceSession("neural_rx.onnx", providers=["CPUExecutionProvider"]),
        "INT8": ort.InferenceSession("neural_rx_static_int8_fixed.onnx", providers=["CPUExecutionProvider"])}

def run_point(snr, est_label, seed):
    phy.config.seed = seed; torch.manual_seed(seed)
    no = float(10 ** (-snr / 10))
    u = torch.randint(0, 2, (N, 192), dtype=torch.float32)
    c = to_np(enc(u)).astype(np.int64)
    s = to_np(qam(torch.tensor(c)))
    x, _ = tx(N)
    xn = to_np(x).copy()
    for i in range(N):
        xn[i, 0, 0][MASK] = s[i]
    y, h = ofdm(torch.tensor(xn, dtype=x.dtype), no)

    if est_label == "genie":
        hm = to_np(h)[:, 0, :, 0, 0, :, :]
    else:
        hh, _ = ESTIMATORS[est_label](y, no)
        hm = to_np(hh)[:, 0, :, 0, 0, :, :]
    h_mean = hm.mean(axis=2, keepdims=True)
    rx = np.transpose(to_np(y)[:, 0], (0, 3, 2, 1))

    res = {}
    for name in ("FP32", "INT8"):
        out = []
        for i in range(N):
            h72 = np.zeros((72, 1, 4), np.complex64)
            h72[12:60] = np.transpose(h_mean[i, :, 0, :], (1, 0))[:, None, :]
            feed = {"rx_slot_real": rx[i:i+1].real.astype(np.float32),
                    "rx_slot_imag": rx[i:i+1].imag.astype(np.float32),
                    "h_hat_real": h72.real[None].astype(np.float32),
                    "h_hat_imag": h72.imag[None].astype(np.float32),
                    "active_dmrs_ports": np.array([[1.0]], np.float32),
                    "dmrs_ofdm_pos": np.array([DMRS_OFDM], np.int32),
                    "dmrs_subcarrier_pos": np.array([DMRS_SC], np.int32)}
            o1 = sess[name].run(None, feed)[0]
            llr = -np.transpose(o1[0, :, 0, :, :], (2, 1, 0))
            out.append(llr[ROWS, COLS].reshape(768))
        uh = to_np(dec(torch.tensor(np.stack(out), dtype=torch.float32)))
        res[name] = int(np.sum(np.any(uh != to_np(u), axis=1)))
    return res

import math, csv
N = 1000
SNRS = [-5.5]
TARGET_ERR = 300
MAX_BLOCKS = 15000
BASE = 1000
rows = [(-6.75,1000,489,745),(-6.5,1000,313,567),(-6.25,2000,321,712),(-6.0,4000,345,874),(-5.75,9000,323,1061)]
for snr in SNRS:
    n = e_f = e_i = b = 0
    while (e_f < TARGET_ERR or e_i < TARGET_ERR) and n < MAX_BLOCKS:
        seed = BASE + 10000 * b + int(round((snr + 10) * 100))
        r = run_point(snr, "LS nn", seed)
        n += N
        e_f += r["FP32"]
        e_i += r["INT8"]
        b += 1
    rows.append((snr, n, e_f, e_i))
    print(f"SNR {snr:6.2f}: n={n:6d} | FP32 {e_f:4d} BLER {e_f/n:.4f} | INT8 {e_i:4d} BLER {e_i/n:.4f}", flush=True)

with open("precision_lsnn_025.csv", "w", newline="") as f:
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

snrs = [r[0] for r in rows]
ns = np.array([r[1] for r in rows], float)
ef = np.array([r[2] for r in rows], float)
ei = np.array([r[3] for r in rows], float)
pf = [e / n for e, n in zip(ef, ns)]
pi = [e / n for e, n in zip(ei, ns)]
cf, ci = cross(snrs, pf), cross(snrs, pi)
print(f"\nPoint: FP32 {cf:.3f} dB | INT8 {ci:.3f} dB | shift {ci - cf:.3f} dB")
rng = np.random.default_rng(1)
shifts = []
for _ in range(2000):
    bf = rng.binomial(ns.astype(int), pf) / ns
    bi = rng.binomial(ns.astype(int), pi) / ns
    a, b = cross(snrs, list(bf), 0.10), cross(snrs, list(bi), 0.10)
    if a is not None and b is not None:
        shifts.append(b - a)
lo, hi = np.percentile(shifts, [2.5, 97.5])
print(f"Shift 95% binomial bootstrap: [{lo:.3f}, {hi:.3f}] dB, half-width {(hi - lo) / 2:.3f} dB, valid resamples {len(shifts)}/2000")

