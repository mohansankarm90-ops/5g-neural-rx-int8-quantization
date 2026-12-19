import re
src = open("paper_run.py", encoding="utf-8").read()
print("calibration call:", [l.strip() for l in src.splitlines() if "SEED_CAL" in l and "make_batch" in l])
print("calibration seed constant:", [l.strip() for l in src.splitlines() if l.strip().startswith("SEED_EVAL, SEED_CAL")])
v = open("verify_all.py", encoding="utf-8").read()
print("60 dB block count in verify_all:", [l.strip() for l in v.splitlines() if "make_batch(100, 60.0" in l])
