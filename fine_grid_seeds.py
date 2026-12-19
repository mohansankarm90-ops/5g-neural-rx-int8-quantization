import os, csv, math
import numpy as np, torch
import onnxruntime as ort
import sionna.phy as phy
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter
from sionna.phy.channel import RayleighBlockFading, OFDMChannel
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mapping import Mapper

os.chdir(r"C:\Users\mohan\qrepro")
SEEDS = [1000, 2000, 3000]
SNRS = [-7.0, -6.75, -6.5, -6.25, -6.0, -5.75, -5.5]
N = 2000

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

def make_batch(B, snr_db, seed):
    phy.config.seed = seed
    no = float(10 ** (-snr_db / 10))
    u = torch.randint(0, 2, (B, 192), dtype=torch.float32)
    c = to_np(enc(u)).astype(np.int64)
    s = to_np(qam(torch.tensor(c)))
    x, _ = tx(B)
    xn = to_np(x).copy()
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
        feeds.append({"rx_slot_real": rx[i:i+1].real.astype(np.float32),
                      "rx_slot_imag": rx[i:i+1].imag.astype(np.float32),
                      "h_hat_real": h72.real[None].astype(np.float32),
                      "h_hat_imag": h72.imag[None].astype(np.float32),
                      "active_dmrs_ports": np.array([[1.0]], np.float32),
                      "dmrs_ofdm_pos": np.array([DMRS_OFDM], np.int32),
                      "dmrs_subcarrier_pos": np.array([DMRS_SC], np.int32)})
    return u.numpy().astype(np.int64), c, feeds

def point(snr, seed, B=N):
    u, c, feeds = make_batch(B, snr, seed)
    res = {}
    for name in ("FP32", "INT8"):
        out = []
        for fd in feeds:
            o1 = sess[name].run(None, fd)[0]
            llr = -np.transpose(o1[0, :, 0, :, :], (2, 1, 0))
            out.append(llr[ROWS, COLS].reshape(768))
        uh = to_np(dec(torch.tensor(np.stack(out), dtype=torch.float32)))
        res[name] = int(np.sum(np.any(uh != u, axis=1)))
    return res

def crossing(snrs, vals, level=0.10):
    for j in range(len(vals) - 1):
        a, b = vals[j], vals[j + 1]
        if a >= level > b and a > 0 and b > 0:
            t = (math.log10(level) - math.log10(a)) / (math.log10(b) - math.log10(a))
            return snrs[j] + t * (snrs[j + 1] - snrs[j])
    return None

# Regression check: must reproduce the verified seed-1000 point at -6.5 dB
reg = point(-6.5, 1000, B=1000)
ok = reg["FP32"] == 42 and reg["INT8"] == 142
print(f"REGRESSION seed 1000, -6.5 dB, N=1000: FP32 {reg['FP32']} (expect 42), "
      f"INT8 {reg['INT8']} (expect 142) -> {'YES' if ok else 'NO'}")

rows = []
for seed in SEEDS:
    for snr in SNRS:
        r = point(snr, seed)
        rows.append((seed, snr, r["FP32"], r["INT8"]))
        print(f"seed {seed:5d}  SNR {snr:6.2f}: FP32 {r['FP32']:4d}/{N}  INT8 {r['INT8']:4d}/{N}")

with open("fine_grid_seeds.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seed", "snr_db", "n_blocks", "fp32_errs", "int8_errs", "fp32_bler", "int8_bler"])
    for seed, snr, a, b in rows:
        w.writerow([seed, snr, N, a, b, f"{a/N:.6f}", f"{b/N:.6f}"])

shifts = []
print()
for seed in SEEDS:
    sub = [r for r in rows if r[0] == seed]
    snrs = [r[1] for r in sub]
    fp = [r[2] / N for r in sub]
    i8 = [r[3] / N for r in sub]
    cf, ci = crossing(snrs, fp), crossing(snrs, i8)
    if cf is None or ci is None:
        print(f"seed {seed}: 10% crossing not bracketed (FP32 {cf}, INT8 {ci})")
        continue
    shifts.append(ci - cf)
    print(f"seed {seed}: FP32 crossing {cf:.3f} dB | INT8 crossing {ci:.3f} dB | shift {ci - cf:.3f} dB")

if len(shifts) > 1:
    print(f"\nShift over {len(shifts)} seeds: mean {np.mean(shifts):.3f} dB, "
          f"sd {np.std(shifts, ddof=1):.3f} dB")
elif shifts:
    print(f"\nShift (single seed): {shifts[0]:.3f} dB")
