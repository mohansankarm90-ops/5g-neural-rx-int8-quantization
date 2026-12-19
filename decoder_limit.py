import os, numpy as np, torch
import sionna.phy as phy
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
os.chdir(r"C:\Users\mohan\qrepro")
phy.config.seed = 2026
enc = LDPC5GEncoder(192, 768)
dec = LDPC5GDecoder(enc, hard_out=True, num_iter=20)
u = torch.randint(0, 2, (100, 192), dtype=torch.float32)
c = enc(u).numpy().astype(np.int64)
base = np.where(c == 1, 8.0, -8.0).astype(np.float32)
rng = np.random.default_rng(7)
for flips in [60, 150, 250, 300, 350]:
    llr = base.copy()
    for i in range(llr.shape[0]):
        llr[i, rng.choice(768, flips, replace=False)] *= -1
    uh = dec(torch.tensor(llr)).numpy()
    print(f"flips/block={flips:3d}: info-bit errors {int(np.sum(uh != u.numpy()))}/{100*192}")
