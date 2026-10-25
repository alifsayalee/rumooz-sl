"""M2 QC: contact sheets (skeleton overlay) for the first 5 finished psl clips and first 5 HFAD clips, plus a
low-hands flag table for every finished clip (left+right detection rate < 20%). Run in .venv.
Output: data/qc/m2/extract/{hfad,psl}/..., data/qc/m2/extract/low_hands_flags.csv
"""
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = ROOT / "data"
rows = [r for r in csv.DictReader(open(data / "landmarks/extract_log.csv", newline="", encoding="utf-8")) if r["ok"] == "1"]
for grp in ("hfad", "psl"):
    out = data / "qc/m2/extract" / grp
    for r in [x for x in rows if x["group"] == grp][:5]:
        npz = data / r["npz"]
        if not (out / f"{npz.stem}_contact.png").exists():
            subprocess.run([sys.executable, str(ROOT / "scripts/qc_landmarks.py"), "--npz", str(npz), "--out", str(out)],
                           stdout=subprocess.DEVNULL, check=True)
fl = data / "qc/m2/extract/low_hands_flags.csv"
with open(fl, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["group", "file", "frames", "fps", "left_hand_rate", "right_hand_rate", "lh_plus_rh", "flag_lt_20pct"])
    for r in rows:
        w.writerow([r["group"], r["file"], r["frames"], r["fps"], r["left_hand_rate"], r["right_hand_rate"],
                    r["lh_plus_rh"], r["low_hands_flag"]])
print("done", len(rows), "clips;", sum(r["low_hands_flag"] == "1" for r in rows), "flagged")
