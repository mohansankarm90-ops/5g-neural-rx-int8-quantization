import csv, math, re
def load(p):
    with open(p, newline="") as f: return list(csv.DictReader(f))
bler = sorted(load("bler_waterfall_1000.csv"), key=lambda r: float(r["snr_db"]))
ber = sorted(load("uncoded_ber_92160.csv"), key=lambda r: float(r["snr_db"]))
print("=== COHERENT WAVEFORM (BLER, 1000 blocks/SNR) ===")
print(f"{'SNR':>6} {'FP32 err':>9} {'FP32 BLER':>10} {'INT8 err':>9} {'INT8 BLER':>10}")
for r in bler:
    print(f"{float(r['snr_db']):6.1f} {int(r['fp32_errs']):9d} {float(r['fp32_bler']):10.4f} {int(r['int8_errs']):9d} {float(r['int8_bler']):10.4f}")
print("\n=== UNCODED BER (92,160 bits/SNR) ===")
print(f"{'SNR':>4} {'FP32 errs':>10} {'INT8 errs':>10} {'INT8/FP32 % more':>17}")
for r in ber:
    fe, ie = int(r["fp32_errs"]), int(r["int8_errs"])
    print(f"{int(float(r['snr_db'])):4d} {fe:10d} {ie:10d} {100*(ie-fe)/fe:16.1f}%")
print("\n=== RESULTS_SUMMARY.TXT (sections 1-3) ===")
txt = open("results_summary.txt", encoding="utf-8").read()
for line in txt.splitlines():
    if re.search(r"median|crossing|Shift|FP32 |INT8 |NeuralRx|^\s*-?\d", line):
        print(line)
