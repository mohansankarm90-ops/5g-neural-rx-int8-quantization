# floor_check.py
import os
import numpy as np, torch
import onnxruntime as ort
import sionna.phy as phy
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter
from sionna.phy.channel import RayleighBlockFading, OFDMChannel
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mapping import Mapper

os.chdir(r"C:\Users\mohan\qrepro")
phy.config.seed = 1002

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
dec_20 = LDPC5GDecoder(enc, hard_out=True, num_iter=20)
dec_50 = LDPC5GDecoder(enc, hard_out=True, num_iter=50)
qam = Mapper("qam", 2)

pm = np.squeeze(to_np(tx.resource_grid.pilot_pattern.mask)).astype(bool)
data_pos = [(s, k) for s in range(12) for k in range(48) if not pm[s, k]][:384]
ROWS = np.array([s for s, _ in data_pos])
COLS = np.array([k for _, k in data_pos])
MASK = np.zeros((12, 48), dtype=bool)
MASK[ROWS, COLS] = True
DMRS_OFDM = [2, 6, 9]
DMRS_SC = [0, 2, 4, 6, 8, 10]

B = 100
no = float(10 ** (-60 / 10))
u = torch.randint(0, 2, (B, 192), dtype=torch.float32)
c = to_np(enc(u)).astype(np.int64)
s = to_np(qam(torch.tensor(c)))
x, _ = tx(B)
xn = to_np(x).copy()
for i in range(B):
    xn[i, 0, 0][MASK] = s[i]
y, h = ofdm(torch.tensor(xn, dtype=x.dtype), no)

# (1) channel spread across OFDM symbols
hn = to_np(h)[:, 0, :, 0, 0, :, :]
spread = np.abs(hn - hn.mean(axis=2, keepdims=True))
ref = np.abs(hn).mean()
print(f"(1) channel spread across symbols / mean |h| = {spread.mean() / ref:.6f}")
print("    (0 means block fading: channel constant over the slot)")

# (2) decoder iterations on the same 60 dB LLRs
sess = ort.InferenceSession("neural_rx.onnx", providers=["CPUExecutionProvider"])
rx = np.transpose(to_np(y)[:, 0], (0, 3, 2, 1))
h_mean = np.mean(hn, axis=2, keepdims=True)
llr_all = []
for i in range(B):
    h72 = np.zeros((72, 1, 4), dtype=np.complex64)
    h72[12:60] = np.transpose(h_mean[i, :, 0, :], (1, 0))[:, None, :]
    feed = {
        "rx_slot_real": rx[i:i+1].real.astype(np.float32),
        "rx_slot_imag": rx[i:i+1].imag.astype(np.float32),
        "h_hat_real": h72.real[None].astype(np.float32),
        "h_hat_imag": h72.imag[None].astype(np.float32),
        "active_dmrs_ports": np.array([[1.0]], dtype=np.float32),
        "dmrs_ofdm_pos": np.array([DMRS_OFDM], dtype=np.int32),
        "dmrs_subcarrier_pos": np.array([DMRS_SC], dtype=np.int32),
    }
    o1 = sess.run(None, feed)[0]
    llr = -np.transpose(o1[0, :, 0, :, :], (2, 1, 0))
    llr_all.append(llr[ROWS, COLS].reshape(768))
llr_np = np.stack(llr_all).astype(np.float32)

raw_err = int(np.sum((llr_np > 0).astype(np.int64) != c))
print(f"(2a) raw LLR sign errors (no decoder): {raw_err}/{B*768}")
llr_t = torch.tensor(llr_np, dtype=torch.float32)
for name, dec in [("20 iter", dec_20), ("50 iter", dec_50)]:
    u_hat = to_np(dec(llr_t))
    bit_err = int(np.sum(u_hat != to_np(u)))
    blk_err = int(np.sum(np.any(u_hat != to_np(u), axis=1)))
    print(f"(2b) LDPC {name}: info-bit errors {bit_err}/{B*192}, block errors {blk_err}/{B}")