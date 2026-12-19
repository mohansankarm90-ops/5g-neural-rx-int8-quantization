# residual_check.py: measure the channel-approximation error at 60 dB and its effect on bits
import numpy as np, torch, os
import onnxruntime as ort
import sionna.phy as phy
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter
from sionna.phy.channel import RayleighBlockFading, OFDMChannel
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mapping import Mapper

os.chdir(r"C:\Users\mohan\qrepro")
phy.config.seed = 1001
def to_np(t): return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)

cfg = PUSCHConfig()
cfg.carrier.n_size_grid = 4; cfg.carrier.subcarrier_spacing = 30
cfg.num_antenna_ports = 1; cfg.num_layers = 1; cfg.n_size_bwp = 4
cfg.symbol_allocation = [0, 12]; cfg.dmrs.dmrs_port_set = [0]
cfg.dmrs.config_type = 1; cfg.dmrs.length = 1; cfg.dmrs.additional_position = 2
cfg.tb.mcs_index = 2
tx = PUSCHTransmitter(cfg, output_domain="freq")
ofdm = OFDMChannel(RayleighBlockFading(1, 4, 1, 1), tx.resource_grid,
                   add_awgn=True, normalize_channel=True, return_channel=True)
enc = LDPC5GEncoder(192, 768); qam = Mapper("qam", 2)

pm = np.squeeze(to_np(tx.resource_grid.pilot_pattern.mask)).astype(bool)
data_pos = [(s, k) for s in range(12) for k in range(48) if not pm[s, k]][:384]
ROWS = np.array([s for s, _ in data_pos]); COLS = np.array([k for _, k in data_pos])
MASK = np.zeros((12, 48), bool); MASK[ROWS, COLS] = True
DMRS_OFDM = [2, 6, 9]; DMRS_SC = [0, 2, 4, 6, 8, 10]

B, no = 100, float(10 ** (-60 / 10))
u = torch.randint(0, 2, (B, 192), dtype=torch.float32)
c = to_np(enc(u)).astype(np.int64)
s = to_np(qam(torch.tensor(c)))
x, _ = tx(B); xn = to_np(x).copy()
for i in range(B): xn[i, 0, 0][MASK] = s[i]
y, h = ofdm(torch.tensor(xn, dtype=x.dtype), no)
hn = to_np(h)                          # [B,1,4,1,1,12,48]: per-symbol channel
rx = np.transpose(to_np(y)[:, 0], (0, 3, 2, 1))   # [B,4,12,48] -> [B,48,12,4] layout checked below

# Channel approximation error: mean-over-symbols vs per-symbol, on the active REs
h_sym = hn[:, 0, :, 0, 0, :, :]                  # [B, 4, 12, 48]
h_mean = np.mean(h_sym, axis=2, keepdims=True)   # [B, 4, 1, 48]
err = np.abs(h_sym - h_mean)[:, :, ROWS, COLS]   # error at active REs
rel = np.linalg.norm(err) / np.linalg.norm(h_sym[:, :, ROWS, COLS])
print(f"mean-channel approximation, relative error on active REs: {rel:.4f}")

sess = ort.InferenceSession("neural_rx.onnx", providers=["CPUExecutionProvider"])
bits = 0
for i in range(B):
    h72 = np.zeros((72, 1, 4), np.complex64)
    h72[12:60, :, :] = np.transpose(h_mean[i, :, 0, :], (1, 0))[:, None, :]
    feed = {
        "rx_slot_real": rx[i:i+1].real.astype(np.float32),
        "rx_slot_imag": rx[i:i+1].imag.astype(np.float32),
        "h_hat_real": h72.real[None].astype(np.float32),
        "h_hat_imag": h72.imag[None].astype(np.float32),
        "active_dmrs_ports": np.array([[1.0]], np.float32),
        "dmrs_ofdm_pos": np.array([DMRS_OFDM], np.int32),
        "dmrs_subcarrier_pos": np.array([DMRS_SC], np.int32),
    }
    o1 = sess.run(None, feed)[0]
    llr = -np.transpose(o1[0, :, 0, :, :], (2, 1, 0))
    bits += int(np.sum((llr[ROWS, COLS].reshape(-1) > 0).astype(np.int64) != c[i]))
print(f"60 dB bit errors with mean-channel input, {B} blocks: {bits}/{B*768}")