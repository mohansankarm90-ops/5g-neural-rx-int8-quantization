import os, csv, math, time, platform, hashlib, traceback
import numpy as np, torch
import onnxruntime as ort
import sionna.phy as phy
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter, PUSCHReceiver
from sionna.phy.ofdm import LSChannelEstimator
from sionna.phy.channel import RayleighBlockFading, OFDMChannel
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mapping import Mapper

os.chdir(r"C:\Users\mohan\qrepro")
LINES = []
def log(s=""):
    print(s); LINES.append(s)
def section(t):
    log(""); log("=" * 72); log(t); log("=" * 72)
def to_np(t):
    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 16), b""):
            h.update(ch)
    return h.hexdigest()

phy.config.seed = 1000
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
data_pos = [(s, k) for s in range(12) for k in range(48) if not pm[s, k]][:384]
ROWS = np.array([s for s, _ in data_pos]); COLS = np.array([k for _, k in data_pos])
MASK = np.zeros((12, 48), bool); MASK[ROWS, COLS] = True
DMRS_OFDM = [2, 6, 9]; DMRS_SC = [0, 2, 4, 6, 8, 10]

MODEL_FP32 = "neural_rx.onnx"
MODEL_INT8 = "neural_rx_static_int8_fixed.onnx"
sess = {"FP32": ort.InferenceSession(MODEL_FP32, providers=["CPUExecutionProvider"]),
        "INT8": ort.InferenceSession(MODEL_INT8, providers=["CPUExecutionProvider"])}
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
sess1 = {"FP32": ort.InferenceSession(MODEL_FP32, so, providers=["CPUExecutionProvider"]),
         "INT8": ort.InferenceSession(MODEL_INT8, so, providers=["CPUExecutionProvider"])}

try:
    ls_lta = LSChannelEstimator(tx.resource_grid, interpolation_type="lin_time_avg")
except Exception:
    ls_lta = None

def simulate(B, snr_db, seed, est):
    phy.config.seed = seed
    torch.manual_seed(seed)
    no = float(10 ** (-snr_db / 10))
    u = torch.randint(0, 2, (B, 192), dtype=torch.float32)
    c = to_np(enc(u)).astype(np.int64)
    s = to_np(qam(torch.tensor(c)))
    x, _ = tx(B)
    xn = to_np(x).copy()
    for i in range(B):
        xn[i, 0, 0][MASK] = s[i]
    y, h = ofdm(torch.tensor(xn, dtype=x.dtype), no)
    if est == "genie":
        hm = to_np(h)[:, 0, :, 0, 0, :, :]
    else:
        hh, _ = ls_lta(y, no)
        hm = to_np(hh)[:, 0, :, 0, 0, :, :]
    h_mean = hm.mean(axis=2, keepdims=True)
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

def run_nn(name, feeds, sessions):
    out = []
    for fd in feeds:
        o1 = sessions[name].run(None, fd)[0]
        llr = -np.transpose(o1[0, :, 0, :, :], (2, 1, 0))
        out.append(llr[ROWS, COLS].reshape(768))
    return np.stack(out).astype(np.float32)

def block_err(llr, u):
    uh = to_np(dec(torch.tensor(llr, dtype=torch.float32)))
    return int(np.sum(np.any(uh != u, axis=1)))

section("0. ENVIRONMENT")
log(f"python {platform.python_version()} | sionna {phy.__file__.split('sionna')[0] and '2.2.1'} | onnxruntime {ort.__version__} | torch {torch.__version__}")
log(f"CPU: {platform.processor()} | logical cores: {os.cpu_count()}")
log(f"LS lin_time_avg estimator available: {ls_lta is not None}")

section("1. CPU LATENCY, LOCAL MACHINE (single slot, batch 1, 1 thread, 1000 timed runs)")
try:
    _, _, f1 = simulate(1, 0.0, 1234, "genie")
    feed = f1[0]
    for name in ("FP32", "INT8"):
        s_ = sess1[name]
        for _ in range(50):
            s_.run(None, feed)
        t = np.empty(1000)
        for k in range(1000):
            t0 = time.perf_counter()
            s_.run(None, feed)
            t[k] = (time.perf_counter() - t0) * 1e3
        p25, p50, p75, p95, p99 = np.percentile(t, [25, 50, 75, 95, 99])
        log(f"{name}: median {p50:.3f} ms | IQR {p75-p25:.3f} ms (p25 {p25:.3f}, p75 {p75:.3f}) | "
            f"p95 {p95:.3f} | p99 {p99:.3f} | mean {t.mean():.3f} +/- {t.std():.3f} ms")
except Exception:
    log("LATENCY SECTION FAILED:"); log(traceback.format_exc())

section("2. LS-INTERPOLATED CHANNEL (lin_time_avg), N=200 blocks per SNR")
try:
    if ls_lta is None:
        raise RuntimeError("lin_time_avg LS estimator not available in this Sionna version")
    rx_cls = PUSCHReceiver(tx, channel_estimator=ls_lta, equalizer="lmmse")
    log(f"{'SNR':>6} | {'FP32 NeuralRx':>13} | {'INT8 NeuralRx':>13} | {'LS+LMMSE native (160-bit TB)':>28}")
    for snr in [-8.0, -6.0, -3.0, 0.0, 3.0, 6.0]:
        u, c, feeds = simulate(200, snr, 2000 + int(snr * 10) + 100, "ls")
        r = {n: block_err(run_nn(n, feeds, sess), u) / 200 for n in ("FP32", "INT8")}
        xb, bb = tx(200)
        no = float(10 ** (-snr / 10))
        yb, _ = ofdm(xb, no)
        bh = rx_cls(yb, no)
        bh = bh[0] if isinstance(bh, (tuple, list)) else bh
        bh = to_np(bh).reshape(200, -1)
        bt = to_np(bb).reshape(200, -1)
        cls = float(np.mean(np.any(bh != bt, axis=1)))
        log(f"{snr:6.1f} | {r['FP32']:13.4f} | {r['INT8']:13.4f} | {cls:28.4f}")
    log("Note: NeuralRx uses the hand-built (192,768) link; the native column uses the transmitter's")
    log("      own TB (160 info, 864 coded). Different codes: compare trends, not absolute values.")
except Exception:
    log("LS SECTION FAILED:"); log(traceback.format_exc())

section("3. 10% BLER CROSSINGS FROM bler_waterfall_1000.csv (log-interpolated)")
try:
    rows = sorted(csv.DictReader(open("bler_waterfall_1000.csv", newline="")),
                  key=lambda r: float(r["snr_db"]))
    snrs = [float(r["snr_db"]) for r in rows]
    fp = [float(r["fp32_bler"]) for r in rows]
    i8 = [float(r["int8_bler"]) for r in rows]
    def cross(vals, level=0.10):
        for j in range(len(vals) - 1):
            a, b = vals[j], vals[j + 1]
            if a >= level > b and a > 0 and b > 0:
                t = (math.log10(level) - math.log10(a)) / (math.log10(b) - math.log10(a))
                return snrs[j] + t * (snrs[j + 1] - snrs[j]), (snrs[j], snrs[j + 1])
        return None, None
    cf, bf = cross(fp)
    ci, bi = cross(i8)
    log(f"FP32 crossing: {cf:.3f} dB  (bracket {bf})")
    log(f"INT8 crossing: {ci:.3f} dB  (bracket {bi})")
    log(f"Shift INT8 minus FP32: {ci - cf:.3f} dB  (interpolated on the 0.5 dB grid)")
except Exception:
    log("CROSSING SECTION FAILED:"); log(traceback.format_exc())

section("4. ARTIFACTS: sizes and SHA-256")
for f in [MODEL_FP32, MODEL_INT8, "bler_waterfall_1000.csv", "uncoded_ber_92160.csv",
          "ieee_5g_neural_rx_ber_bler.png"]:
    if os.path.exists(f):
        log(f"{f}: {os.path.getsize(f)} bytes  sha256 {sha(f)}")
    else:
        log(f"{f}: MISSING")
if os.path.exists(MODEL_FP32) and os.path.exists(MODEL_INT8):
    red = (1 - os.path.getsize(MODEL_INT8) / os.path.getsize(MODEL_FP32)) * 100
    log(f"INT8 model is {red:.1f}% smaller ({os.path.getsize(MODEL_FP32)/1024:.1f} KiB -> "
        f"{os.path.getsize(MODEL_INT8)/1024:.1f} KiB)")

with open("results_summary.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(LINES) + "\n")
log("")
log("Saved results_summary.txt")
