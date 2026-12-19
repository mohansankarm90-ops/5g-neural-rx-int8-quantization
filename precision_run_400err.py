import os, csv, math
import numpy as np, torch
import onnxruntime as ort
import sionna.phy as phy
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter
from sionna.phy.channel import RayleighBlockFading, OFDMChannel
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mapping import Mapper

os.chdir(r"C:\Users\mohan\qrepro")
BASE = 1000
SNRS = [-7.0, -6.75, -6.5, -6.25, -6.0, -5.75, -5.5]
TARGET_ERR = 400
MAX_BLOCKS = 25000
BATCH = 1000
BOOT = 4000
ABS_HALFWIDTH_TARGET = 0.03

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

def block_errors(B, snr, seed):
    u, c, feeds = make_batch(B, snr, seed)
    out = {}
    for name in ("FP32", "INT8"):
        llrs = []
        for fd in feeds:
            o1 = sess[name].run(None, fd)[0]
            llr = -np.transpose(o1[0, :, 0, :, :], (2, 1, 0))
            llrs.append(llr[ROWS, COLS].reshape(768))
        uh = to_np(dec(torch.tensor(np.stack(llrs), dtype=torch.float32)))
        out[name] = np.any(uh != u, axis=1)
    return out["FP32"], out["INT8"]

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return max(0.0, c - h), min(1.0, c + h)

def crossing(snrs, p, level=0.10):
    for j in range(len(p) - 1):
        a, b = p[j], p[j + 1]
        if a >= level > b and a > 0 and b > 0:
            t = (math.log10(level) - math.log10(a)) / (math.log10(b) - math.log10(a))
            return snrs[j] + t * (snrs[j + 1] - snrs[j])
    return None

print("=== STEP 0: REGRESSION (must match verified seed-1000 point) ===")
u_r, c_r, feeds_r = make_batch(1000, -6.5, 1000)
reg = {}
for name in ("FP32", "INT8"):
    llrs = []
    for fd in feeds_r:
        o1 = sess[name].run(None, fd)[0]
        llr = -np.transpose(o1[0, :, 0, :, :], (2, 1, 0))
        llrs.append(llr[ROWS, COLS].reshape(768))
    uh = to_np(dec(torch.tensor(np.stack(llrs), dtype=torch.float32)))
    reg[name] = int(np.sum(np.any(uh != u_r, axis=1)))
ok = reg["FP32"] == 42 and reg["INT8"] == 142
print(f"FP32 {reg['FP32']} (expect 42), INT8 {reg['INT8']} (expect 142) -> {'PASS' if ok else 'FAIL'}")
if not ok:
    raise SystemExit("Regression failed. Do not collect new data until this passes.")

print("\n=== STEP 1: ADAPTIVE SAMPLING, paired blocks, stop at 100 errors per precision ===")
rows = []
for snr in SNRS:
    n = e_f = e_i = b = 0
    while (e_f < TARGET_ERR or e_i < TARGET_ERR) and n < MAX_BLOCKS:
        seed = BASE + 10000 * b + int(round((snr + 10) * 100))
        f_err, i_err = block_errors(BATCH, snr, seed)
        n += BATCH
        e_f += int(f_err.sum())
        e_i += int(i_err.sum())
        b += 1
    rows.append((snr, n, e_f, e_i))
    lf, hf = wilson(e_f, n)
    li, hi = wilson(e_i, n)
    print(f"SNR {snr:6.2f}: n={n:6d} | FP32 {e_f:4d} err BLER {e_f/n:.4f} [{lf:.4f},{hf:.4f}] | "
          f"INT8 {e_i:4d} err BLER {e_i/n:.4f} [{li:.4f},{hi:.4f}]")

with open("precision_points_400err.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["snr_db", "n_blocks", "fp32_errs", "int8_errs", "fp32_bler", "int8_bler"])
    for snr, n, a, b in rows:
        w.writerow([snr, n, a, b, f"{a/n:.6f}", f"{b/n:.6f}"])

print("\n=== STEP 2: 10% CROSSINGS AND SHIFT, parametric bootstrap ===")
snrs = [r[0] for r in rows]
pf = [r[2] / r[1] for r in rows]
pi = [r[3] / r[1] for r in rows]
cf0, ci0 = crossing(snrs, pf), crossing(snrs, pi)
print(f"Point estimates: FP32 {cf0:.3f} dB | INT8 {ci0:.3f} dB | shift {ci0 - cf0:.3f} dB")

rng = np.random.default_rng(12345)
cf_s, ci_s, sh_s = [], [], []
for _ in range(BOOT):
    bf = [rng.binomial(n, a / n) / n for (_, n, a, _) in rows]
    bi = [rng.binomial(n, b / n) / n for (_, n, _, b) in rows]
    cf, ci = crossing(snrs, bf), crossing(snrs, bi)
    if cf is not None and ci is not None:
        cf_s.append(cf); ci_s.append(ci); sh_s.append(ci - cf)
sh_lo, sh_hi = np.percentile(sh_s, [2.5, 97.5])
half = (sh_hi - sh_lo) / 2
print(f"Shift 95% bootstrap interval: [{sh_lo:.3f}, {sh_hi:.3f}] dB, half-width {half:.3f} dB")
print(f"FP32 crossing 95%: [{np.percentile(cf_s,2.5):.3f}, {np.percentile(cf_s,97.5):.3f}] dB")
print(f"INT8 crossing 95%: [{np.percentile(ci_s,2.5):.3f}, {np.percentile(ci_s,97.5):.3f}] dB")
print(f"Precision target (half-width <= {ABS_HALFWIDTH_TARGET} dB): {'MET' if half <= ABS_HALFWIDTH_TARGET else 'NOT MET, add blocks or SNR points near 0.10'}")

