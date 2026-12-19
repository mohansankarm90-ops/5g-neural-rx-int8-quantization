# repro_check.py
# Purpose: find out whether the native PUSCH chain reproduces bler_waterfall_1000.csv.
# Fill the three marked hooks with your own cells; nothing else is assumed.
import numpy as np
import pandas as pd
import onnxruntime as ort
import torch

SEED = 1000
N_BLOCKS = 1000
CHECK_SNRS = [-8.0, -6.0, -5.0]
LOCKED = pd.read_csv("bler_waterfall_1000.csv").set_index("snr_db")

sess_fp32 = ort.InferenceSession("neural_rx.onnx", providers=["CPUExecutionProvider"])
sess_int8 = ort.InferenceSession("neural_rx_static_int8_clean.onnx", providers=["CPUExecutionProvider"])

# ---- HOOK 1: your native chain, from your existing cells ----
# Must return, for one SNR and one seed:
#   tb_bits   : (N_BLOCKS, 192) transmitted info bits
#   llr_864   : (N_BLOCKS, 864) grid-ordered LLRs from the ONNX output,
#               with muted positions zeroed, built exactly as in your final cell
# def build_native_batch(snr_db, n_blocks, seed): ...

# ---- HOOK 2: decoder ----
# def decode(llr_864): return b_hat (N_BLOCKS, 192)  via pusch_rx_lmmse._tb_decoder

def block_errors(sess, llr_fn, tb_bits, snr):
    err = 0
    for i in range(tb_bits.shape[0]):
        feed = llr_fn(i)  # your feed builder
        o1 = sess.run(None, feed)[0]
        llr = build_llr_from_o1(o1)  # your inner-loop mapping
        b_hat = decode(llr)
        err += int(np.any(b_hat[0] != tb_bits[i]))
    return err

# ---- Comparison (runs once Hooks 1 and 2 are filled) ----
# for snr in CHECK_SNRS:
#     tb_bits, llr_fn = build_native_batch(snr, N_BLOCKS, SEED)
#     e32 = block_errors(sess_fp32, llr_fn, tb_bits, snr)
#     e8  = block_errors(sess_int8, llr_fn, tb_bits, snr)
#     print(snr, "FP32", e32, "locked", LOCKED.loc[snr, "fp32_errs"],
#                "INT8", e8, "locked", LOCKED.loc[snr, "int8_errs"])