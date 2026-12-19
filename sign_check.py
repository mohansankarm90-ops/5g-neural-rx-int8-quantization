import os, numpy as np, torch
import sionna.phy as phy
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
phy.config.seed = 2025
enc = LDPC5GEncoder(192, 768)
dec = LDPC5GDecoder(enc, hard_out=True, num_iter=20)
u = torch.randint(0, 2, (50, 192), dtype=torch.float32)
c = enc(u).numpy().astype(np.int64)
for label, llr in [
    ("LLR>0 means bit 0 (+8 where c=0)", np.where(c == 0, 8.0, -8.0)),
    ("LLR>0 means bit 1 (+8 where c=1)", np.where(c == 1, 8.0, -8.0)),
]:
    uh = dec(torch.tensor(llr, dtype=torch.float32)).numpy()
    print(f"{label}: info-bit errors {int(np.sum(uh != u.numpy()))}/{50*192}")
