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

def run_point(snr, est_label):
    phy.config.seed = SEED + int(snr * 10) + 1000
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

labels = ["genie"] + list(ESTIMATORS.keys())
table = []
for lab in labels:
    for snr in SNRS:
        r = run_point(snr, lab)
        table.append((lab, snr, r["FP32"], r["INT8"]))
        print(f"{lab:16s} SNR {snr:5.1f}: FP32 {r['FP32']:4d}/{N}  INT8 {r['INT8']:4d}/{N}")

with open("estimator_sweep.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["estimator", "snr_db", "n_blocks", "fp32_errs", "int8_errs", "fp32_bler", "int8_bler"])
    for lab, snr, a, b in table:
        w.writerow([lab, snr, N, a, b, f"{a/N:.6f}", f"{b/N:.6f}"])
print("\nWrote estimator_sweep.csv")
