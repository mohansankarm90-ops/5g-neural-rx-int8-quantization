import os, csv, numpy as np, torch
import onnxruntime as ort
import sionna.phy as phy
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter
from sionna.phy.channel import RayleighBlockFading, OFDMChannel
from sionna.phy.fec.ldpc import LDPC5GEncoder
from sionna.phy.mapping import Mapper
os.chdir(r"C:\Users\mohan\qrepro")
SEED = 1000; phy.config.seed = SEED; torch.manual_seed(SEED); np.random.seed(SEED)
def to_np(t): return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
cfg = PUSCHConfig()
cfg.carrier.n_size_grid = 4; cfg.carrier.subcarrier_spacing = 30
cfg.num_antenna_ports = 1; cfg.num_layers = 1; cfg.n_size_bwp = 4
cfg.symbol_allocation = [0, 12]; cfg.dmrs.dmrs_port_set = [0]
cfg.dmrs.config_type = 1; cfg.dmrs.length = 1; cfg.dmrs.additional_position = 2
cfg.tb.mcs_index = 2
tx = PUSCHTransmitter(cfg, output_domain="freq")
ofdm = OFDMChannel(RayleighBlockFading(1, 4, 1, 1), tx.resource_grid, add_awgn=True, normalize_channel=True, return_channel=True)
enc = LDPC5GEncoder(192, 768); qam = Mapper("qam", 2)
pm = np.squeeze(to_np(tx.resource_grid.pilot_pattern.mask)).astype(bool)
data_pos = [(s, k) for s in range(12) for k in range(48) if not pm[s, k]][:384]
ROWS = np.array([s for s, _ in data_pos]); COLS = np.array([k for _, k in data_pos])
MASK = np.zeros((12, 48), bool); MASK[ROWS, COLS] = True
DMRS_OFDM = [2, 6, 9]; DMRS_SC = [0, 2, 4, 6, 8, 10]
sess = {"FP32": ort.InferenceSession("neural_rx.onnx", providers=["CPUExecutionProvider"]),
        "INT8": ort.InferenceSession("neural_rx_static_int8_fixed.onnx", providers=["CPUExecutionProvider"])}
def make_batch(B, snr_db, seed):
    phy.config.seed = seed
    no = float(10 ** (-snr_db / 10))
    u = torch.randint(0, 2, (B, 192), dtype=torch.float32)
    c = to_np(enc(u)).astype(np.int64); s = to_np(qam(torch.tensor(c)))
    x, _ = tx(B); xn = to_np(x).copy()
    for i in range(B): xn[i, 0, 0][MASK] = s[i]
    y, h = ofdm(torch.tensor(xn, dtype=x.dtype), no)
    hn = to_np(h)[:, 0, :, 0, 0, :, :]; h_mean = hn.mean(axis=2, keepdims=True)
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
    return c, feeds
with open("uncoded_ber_92160.csv", newline="") as f:
    saved = {int(float(r["snr_db"])): r for r in csv.DictReader(f)}
print(f"{'SNR':>4} | {'FP32 rederived':>15} {'saved':>6} | {'INT8 rederived':>15} {'saved':>6} | match")
all_match = True
for snr in sorted(saved.keys()):
    c, feeds = make_batch(120, snr, SEED)
    res = {}
    for n in ("FP32", "INT8"):
        errs = 0
        for i, fd in enumerate(feeds):
            o1 = sess[n].run(None, fd)[0]
            llr = -np.transpose(o1[0, :, 0, :, :], (2, 1, 0))
            hard = (llr[ROWS, COLS].reshape(768) > 0).astype(np.int64)
            errs += int(np.sum(hard != c[i]))
        res[n] = errs
    sf, si = int(saved[snr]["fp32_errs"]), int(saved[snr]["int8_errs"])
    ok = (res["FP32"] == sf and res["INT8"] == si)
    all_match &= ok
    print(f"{snr:4d} | {res['FP32']:>15d} {sf:>6d} | {res['INT8']:>15d} {si:>6d} | {'YES' if ok else 'NO'}")
print("\nALL BER POINTS MATCH SAVED CSV" if all_match else "\nMISMATCH: see rows marked NO")
