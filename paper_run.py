# paper_run.py
# Corrected pipeline (Option B): hand-built LDPC k=192, n=768, rate 1/4, placed on the first
# 384 of the 432 non-pilot data REs in symbol-major order. DMRS = transmitter pilot symbols
# [2,6,9] with the 6-subcarrier comb the model accepts. INT8 model recalibrated on this geometry.
import os, csv, hashlib, time, platform
import numpy as np
import torch
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat
from onnxruntime.quantization.shape_inference import quant_pre_process
import sionna
import sionna.phy as phy
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter
from sionna.phy.channel import RayleighBlockFading, OFDMChannel
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mapping import Mapper

WORK = r"C:\Users\mohan\qrepro"
os.chdir(WORK)
T0 = time.time()

FP32_PATH = "neural_rx.onnx"
PREP_PATH = "neural_rx_prep.onnx"
INT8_PATH = "neural_rx_static_int8_fixed.onnx"
SEED_EVAL, SEED_CAL = 1000, 99
K_INFO, N_CODED = 192, 768
DMRS_SC = [0, 2, 4, 6, 8, 10]
SNRS_BLER = [-8.0, -7.5, -7.0, -6.5, -6.0, -5.5, -5.0, -4.5, -4.0, -3.0, 0.0]
SNRS_BER = [0, 3, 6, 9, 12, 15]
N_BLER, N_BER_SLOTS, N_GATE = 1000, 120, 200

assert os.path.exists(FP32_PATH), f"missing {FP32_PATH} in {WORK}"

def to_np(t):
    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)

def set_seed(s):
    phy.config.seed = s
    torch.manual_seed(s)
    np.random.seed(s)

def wilson(k, n, z=1.96):
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()

# ---------- 1. Link objects (same PUSCH configuration as the notebook) ----------
set_seed(SEED_EVAL)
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
chan = RayleighBlockFading(num_rx=1, num_rx_ant=4, num_tx=1, num_tx_ant=1)
ofdm = OFDMChannel(chan, tx.resource_grid, add_awgn=True, normalize_channel=True, return_channel=True)
enc = LDPC5GEncoder(K_INFO, N_CODED)
dec = LDPC5GDecoder(enc, hard_out=True, num_iter=20)
qam = Mapper("qam", 2)

# ---------- 2. Geometry from the transmitter's own pilot pattern ----------
pm = np.squeeze(to_np(tx.resource_grid.pilot_pattern.mask)).astype(bool)      # [12, 48]
DMRS_OFDM = sorted(set(np.where(pm.any(axis=1))[0].tolist()))
assert DMRS_OFDM == [2, 6, 9], f"unexpected pilot symbols {DMRS_OFDM}"
data_pos = [(s, k) for s in range(12) for k in range(48) if not pm[s, k]]
assert len(data_pos) == 432, len(data_pos)
chosen = data_pos[:384]
ROWS = np.array([s for s, _ in chosen])
COLS = np.array([k for _, k in chosen])
MASK = np.zeros((12, 48), dtype=bool)
MASK[ROWS, COLS] = True
assert int(MASK.sum()) == 384

# ---------- 3. Batch generator: LDPC codeword -> QPSK on MASK -> channel -> model feeds ----------
def make_batch(B, snr_db, seed):
    set_seed(seed)
    no = float(10.0 ** (-snr_db / 10.0))
    u = torch.randint(0, 2, (B, K_INFO), dtype=torch.float32)
    c = to_np(enc(u)).astype(np.int64)                                 # [B, 768]
    s = to_np(qam(torch.tensor(c)))                                    # [B, 384]
    x, _ = tx(B)
    x_np = to_np(x).copy()                                             # [B,1,1,12,48]
    for i in range(B):
        x_np[i, 0, 0][MASK] = s[i]
    y, h = ofdm(torch.tensor(x_np, dtype=x.dtype), no)
    hn = to_np(h)
    h_true = np.transpose(np.mean(hn[:, 0, :, 0, 0, :, :], axis=-2), (0, 2, 1))[:, :, None, :]
    rx = np.transpose(to_np(y)[:, 0, :, :, :], (0, 3, 2, 1))
    feeds = []
    for i in range(B):
        h72 = np.zeros((72, 1, 4), dtype=np.complex64)
        h72[12:60] = h_true[i]
        feeds.append({
            "rx_slot_real": rx[i:i+1].real.astype(np.float32),
            "rx_slot_imag": rx[i:i+1].imag.astype(np.float32),
            "h_hat_real": h72.real[None].astype(np.float32),
            "h_hat_imag": h72.imag[None].astype(np.float32),
            "active_dmrs_ports": np.array([[1.0]], np.float32),
            "dmrs_ofdm_pos": np.array([DMRS_OFDM], np.int32),
            "dmrs_subcarrier_pos": np.array([DMRS_SC], np.int32),
        })
    return to_np(u).astype(np.float32), c, feeds

# ---------- 4. Recalibrate the INT8 model on the corrected geometry ----------
class CalReader(CalibrationDataReader):
    def __init__(self, feeds):
        self.it = iter(feeds)
    def get_next(self):
        return next(self.it, None)

for p in (PREP_PATH, INT8_PATH):
    if os.path.exists(p):
        os.remove(p)
quant_pre_process(FP32_PATH, PREP_PATH, skip_symbolic_shape=True)
_, _, cal_feeds = make_batch(40, 10.0, SEED_CAL)
quantize_static(PREP_PATH, INT8_PATH, CalReader(cal_feeds),
                quant_format=QuantFormat.QDQ, weight_type=QuantType.QInt8)

# ---------- 5. Sessions and model runner ----------
sess = {
    "FP32": ort.InferenceSession(FP32_PATH, providers=["CPUExecutionProvider"]),
    "INT8": ort.InferenceSession(INT8_PATH, providers=["CPUExecutionProvider"]),
}

def run_model(name, feeds):
    llrs = []
    for fd in feeds:
        o1 = sess[name].run(None, fd)[0]                               # [1,2,1,48,12]
        llr = -np.transpose(o1[0, :, 0, :, :], (2, 1, 0))              # [sym, sc, bit]
        llrs.append(llr[ROWS, COLS].reshape(N_CODED))                  # codeword order
    llr_all = np.stack(llrs).astype(np.float32)
    u_hat = to_np(dec(torch.tensor(llr_all, dtype=torch.float32)))
    return llr_all, u_hat

def count_errors(llr_all, u_hat, c, u):
    bit_err = int(np.sum((llr_all > 0).astype(np.int64) != c))
    blk_err = int(np.sum(np.any(u_hat != u, axis=1)))
    return bit_err, blk_err

# ---------- 6. 60 dB noise-free gate (relative criterion) ----------
u, c, feeds = make_batch(N_GATE, 60.0, SEED_EVAL + 1)
gate = {}
for name in ("FP32", "INT8"):
    llr_all, uh = run_model(name, feeds)
    gate[name] = count_errors(llr_all, uh, c, u)
gate_lines = [
    f"60 dB gate (N={N_GATE} blocks, {c.size} coded bits per precision):",
    f"  FP32: {gate['FP32'][0]} bit errors, {gate['FP32'][1]} block errors",
    f"  INT8: {gate['INT8'][0]} bit errors, {gate['INT8'][1]} block errors",
]
if gate["FP32"][0] > 0:
    gate_lines.append(f"  INT8/FP32 bit-error ratio: {gate['INT8'][0] / gate['FP32'][0]:.2f}")
with open("gate_60dB.txt", "w") as f:
    f.write("\n".join(gate_lines) + "\n")
print("\n".join(gate_lines))

# ---------- 7. BLER waterfall (genie CSI), N = 1000 blocks per SNR ----------
bler_rows = []
for snr in SNRS_BLER:
    u, c, feeds = make_batch(N_BLER, snr, SEED_EVAL)
    r = {}
    for name in ("FP32", "INT8"):
        llr_all, uh = run_model(name, feeds)
        r[name] = count_errors(llr_all, uh, c, u)
    bler_rows.append((snr, N_BLER, r["FP32"][1], r["INT8"][1]))
    print(f"BLER SNR {snr:5.1f}: FP32 {r['FP32'][1]}/{N_BLER}  INT8 {r['INT8'][1]}/{N_BLER}")

with open("bler_waterfall_1000.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["snr_db", "n_blocks", "fp32_errs", "fp32_bler", "fp32_ci_lo", "fp32_ci_hi",
                "int8_errs", "int8_bler", "int8_ci_lo", "int8_ci_hi"])
    for snr, nb, fe, ie in bler_rows:
        flo, fhi = wilson(fe, nb)
        ilo, ihi = wilson(ie, nb)
        w.writerow([f"{snr:.1f}", nb, fe, f"{fe/nb:.6f}", f"{flo:.6f}", f"{fhi:.6f}",
                    ie, f"{ie/nb:.6f}", f"{ilo:.6f}", f"{ihi:.6f}"])

# ---------- 8. Uncoded BER: 120 slots x 768 coded bits = 92,160 bits per SNR ----------
ber_rows = []
for snr in SNRS_BER:
    u, c, feeds = make_batch(N_BER_SLOTS, snr, SEED_EVAL)
    r = {}
    for name in ("FP32", "INT8"):
        llr_all, _ = run_model(name, feeds)
        r[name] = int(np.sum((llr_all > 0).astype(np.int64) != c))
    nbits = N_BER_SLOTS * N_CODED
    ber_rows.append((snr, nbits, r["FP32"], r["INT8"]))
    print(f"BER SNR {snr:3d}: FP32 {r['FP32']}/{nbits}  INT8 {r['INT8']}/{nbits}")

with open("uncoded_ber_92160.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["snr_db", "n_bits", "fp32_errs", "fp32_ber", "fp32_ci_lo", "fp32_ci_hi",
                "int8_errs", "int8_ber", "int8_ci_lo", "int8_ci_hi", "rel_gap_pct"])
    for snr, nb, fe, ie in ber_rows:
        flo, fhi = wilson(fe, nb)
        ilo, ihi = wilson(ie, nb)
        rel = (ie - fe) / fe * 100.0 if fe else float("nan")
        w.writerow([snr, nb, fe, f"{fe/nb:.6f}", f"{flo:.6f}", f"{fhi:.6f}",
                    ie, f"{ie/nb:.6f}", f"{ilo:.6f}", f"{ihi:.6f}", f"{rel:+.2f}"])

# ---------- 9. Provenance: versions, seeds, hashes ----------
log = [
    f"python {platform.python_version()} | sionna {sionna.__version__} | onnxruntime {ort.__version__} | torch {torch.__version__}",
    f"seeds: eval={SEED_EVAL} gate={SEED_EVAL+1} calibration={SEED_CAL}",
    f"DMRS symbols (from pattern): {DMRS_OFDM} | DMRS subcarriers (model input): {DMRS_SC}",
    f"active data REs: {int(MASK.sum())} (first 384 of 432 non-pilot REs, symbol-major)",
    f"elapsed: {time.time()-T0:.1f} s",
]
for f in [FP32_PATH, INT8_PATH, "bler_waterfall_1000.csv", "uncoded_ber_92160.csv", "gate_60dB.txt"]:
    log.append(f"sha256 {f}: {sha256(f)}")
    log.append(f"size   {f}: {os.path.getsize(f)} bytes")
with open("run_log.txt", "w") as f:
    f.write("\n".join(log) + "\n")
print("\n".join(log))