import os, csv, hashlib
import numpy as np, torch
import onnxruntime as ort
import sionna.phy as phy
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter
from sionna.phy.channel import RayleighBlockFading, OFDMChannel
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mapping import Mapper

os.chdir(r"C:\Users\mohan\qrepro")
SEED = 1000
phy.config.seed = SEED
torch.manual_seed(SEED)
np.random.seed(SEED)

def to_np(t):
    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)

report = []
def check(name, ok, detail=""):
    report.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")

import sionna, onnxruntime
check("versions", sionna.__version__ == "2.2.1" and onnxruntime.__version__ == "1.32.0",
      f"sionna {sionna.__version__}, onnxruntime {onnxruntime.__version__}")
for f in ["neural_rx.onnx", "neural_rx_static_int8_fixed.onnx",
          "bler_waterfall_1000.csv", "uncoded_ber_92160.csv"]:
    check(f"file present: {f}", os.path.exists(f))

cfg = PUSCHConfig()
cfg.carrier.n_size_grid = 4; cfg.carrier.subcarrier_spacing = 30
cfg.num_antenna_ports = 1; cfg.num_layers = 1; cfg.n_size_bwp = 4
cfg.symbol_allocation = [0, 12]; cfg.dmrs.dmrs_port_set = [0]
cfg.dmrs.config_type = 1; cfg.dmrs.length = 1; cfg.dmrs.additional_position = 2
cfg.tb.mcs_index = 2
tx = PUSCHTransmitter(cfg, output_domain="freq")
ofdm = OFDMChannel(RayleighBlockFading(1, 4, 1, 1), tx.resource_grid,
                   add_awgn=True, normalize_channel=True, return_channel=True)
enc = LDPC5GEncoder(192, 768)
dec = LDPC5GDecoder(enc, hard_out=True, num_iter=20)
qam = Mapper("qam", 2)

pm = np.squeeze(to_np(tx.resource_grid.pilot_pattern.mask)).astype(bool)
pilot_syms = sorted(set(np.where(pm.any(axis=1))[0].tolist()))
check("pilot symbols = [2,6,9]", pilot_syms == [2, 6, 9], f"{pilot_syms}")
data_pos = [(s, k) for s in range(12) for k in range(48) if not pm[s, k]]
check("non-pilot REs = 432", len(data_pos) == 432, f"{len(data_pos)}")
chosen = data_pos[:384]
ROWS = np.array([s for s, _ in chosen]); COLS = np.array([k for _, k in chosen])
MASK = np.zeros((12, 48), bool); MASK[ROWS, COLS] = True
DMRS_OFDM = [2, 6, 9]; DMRS_SC = [0, 2, 4, 6, 8, 10]

sess = {"FP32": ort.InferenceSession("neural_rx.onnx", providers=["CPUExecutionProvider"]),
        "INT8": ort.InferenceSession("neural_rx_static_int8_fixed.onnx", providers=["CPUExecutionProvider"])}

def make_batch(B, snr_db, seed):
    phy.config.seed = seed
    no = float(10 ** (-snr_db / 10))
    u = torch.randint(0, 2, (B, 192), dtype=torch.float32)
    c = to_np(enc(u)).astype(np.int64)
    s = to_np(qam(torch.tensor(c)))
    x, _ = tx(B); xn = to_np(x).copy()
    for i in range(B):
        xn[i, 0, 0][MASK] = s[i]
    y, h = ofdm(torch.tensor(xn, dtype=x.dtype), no)
    hn = to_np(h)[:, 0, :, 0, 0, :, :]
    h_mean = hn.mean(axis=2, keepdims=True)
    rx = np.transpose(to_np(y)[:, 0], (0, 3, 2, 1))
    feeds = []
    for i in range(B):
        h72 = np.zeros((72, 1, 4), np.complex64)
        h72[12:60] = np.transpose(h_mean[i, :, 0, :], (1, 0))[:, None, :]
        feeds.append({
            "rx_slot_real": rx[i:i+1].real.astype(np.float32),
            "rx_slot_imag": rx[i:i+1].imag.astype(np.float32),
            "h_hat_real": h72.real[None].astype(np.float32),
            "h_hat_imag": h72.imag[None].astype(np.float32),
            "active_dmrs_ports": np.array([[1.0]], np.float32),
            "dmrs_ofdm_pos": np.array([DMRS_OFDM], np.int32),
            "dmrs_subcarrier_pos": np.array([DMRS_SC], np.int32),
        })
    return u.numpy().astype(np.int64), c, feeds, hn

def llrs_from(name, feeds):
    out = []
    for fd in feeds:
        o1 = sess[name].run(None, fd)[0]
        llr = -np.transpose(o1[0, :, 0, :, :], (2, 1, 0))
        out.append(llr[ROWS, COLS].reshape(768))
    return np.stack(out).astype(np.float32)

# 1. Block fading (tolerance covers float32 precision)
u0, c0, f0, hn0 = make_batch(100, 60.0, SEED + 2)
spread = np.abs(hn0 - hn0.mean(axis=2, keepdims=True)).mean() / np.abs(hn0).mean()
check("block fading: channel constant over slot", spread < 1e-6, f"spread={spread:.2e}")

# 2. Decoder on clean LLRs, convention: positive LLR = bit 1
llr_clean = np.where(c0 == 1, 8.0, -8.0).astype(np.float32)
uh = to_np(dec(torch.tensor(llr_clean)))
ce = int(np.sum(uh != u0))
check("decoder: clean LLRs recover info bits", ce == 0, f"errs={ce}")

# 3. Decoder responds to corrupted input
rng = np.random.default_rng(7)
llr_bad = llr_clean.copy()
for i in range(llr_bad.shape[0]):
    llr_bad[i, rng.choice(768, 150, replace=False)] *= -1
uhb = to_np(dec(torch.tensor(llr_bad)))
bad = int(np.sum(uhb != u0))
check("decoder responds to corrupted input", bad > 0, f"info-bit errs={bad}")

# 4. 60 dB floor: raw vs decoded (FP32)
L60 = llrs_from("FP32", f0)
raw = int(np.sum((L60 > 0).astype(np.int64) != c0))
dec_err = int(np.sum(to_np(dec(torch.tensor(L60))) != u0))
check("60 dB raw LLR sign errors (FP32), N=100", raw > 0, f"{raw}/{100*768}")
check("60 dB decoded info-bit errors (FP32), N=100", dec_err == 0, f"{dec_err}/{100*192}")

# 5. Locked CSV: recompute one waterfall point and compare
with open("bler_waterfall_1000.csv", newline="") as f:
    rows = list(csv.DictReader(f))
probe = -6.5
u1, c1, f1, _ = make_batch(1000, probe, SEED)
row = [r for r in rows if abs(float(r["snr_db"]) - probe) < 1e-9][0]
for n in ("FP32", "INT8"):
    L = llrs_from(n, f1)
    got = int(np.sum(np.any(to_np(dec(torch.tensor(L))) != u1, axis=1)))
    want = int(row["fp32_errs" if n == "FP32" else "int8_errs"])
    check(f"BLER @ {probe} dB {n} matches CSV", got == want, f"recomputed {got} vs CSV {want}")

# 6. Wilson intervals recomputed from the counts
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d; h = z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return max(0, c-h), min(1, c+h)
bad_ci = 0
for r in rows:
    lo, hi = wilson(int(r["fp32_errs"]), int(r["n_blocks"]))
    if abs(lo - float(r["fp32_ci_lo"])) > 1e-5 or abs(hi - float(r["fp32_ci_hi"])) > 1e-5:
        bad_ci += 1
check("Wilson CIs in BLER CSV match recomputation", bad_ci == 0, f"mismatched rows={bad_ci}")

n_pass = sum(1 for _, ok in report if ok)
print(f"\n=== SUMMARY: {n_pass}/{len(report)} checks passed ===")
