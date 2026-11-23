r"""How many of PakSign's 273 TEST clips hold a pose-glitch frame (collapsed shoulders)? Points only.

No model, no prediction file and no score is read: this only counts frames in the test clips' landmark files, with the
definition of docs/ml/HFAD_REP12_PLAN.md section 9a. Only totals are written (per person and overall; no per-clip
row), so the output can be committed.

usage: .venv\Scripts\python -I scripts\analysis\rep12_glitch_paksign_test.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import rep12_glitch_sets as gs  # noqa: E402

OUT = ROOT / "results" / "analysis_hfad_rep12" / "glitch_paksign_test.json"


def main() -> None:
    with open(ROOT / "configs" / "paksign_test.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("word_id")]
    by = defaultdict(lambda: {"clips": 0, "frames": 0, "glitch_frames": 0, "clips_with_a_glitch": 0, "longest_run": 0})
    for r in rows:
        assert not r["start_frame"] and not r["end_frame"], "the test clips are whole files"
        lm, meta = gs.load(ROOT / "data" / "landmarks" / r["npz_path"])
        bad, med = gs.glitch_mask(lm, float(meta.get("width") or 1280), float(meta.get("height") or 720))
        for key in (r["signer"], "all"):
            b = by[key]
            b["clips"] += 1
            b["frames"] += len(lm)
            b["glitch_frames"] += int(bad.sum())
            b["clips_with_a_glitch"] += int(bad.any())
            if bad.any():
                b["longest_run"] = max(b["longest_run"], max(e - s + 1 for s, e in gs.runs(bad)))
    res = {"definition": f"shoulder width (pose 11, 12, pixels) under {gs.GLITCH_RATIO} of the file's median",
           "list": "configs/paksign_test.csv", "by_person": {k: by[k] for k in sorted(by)}}
    for k, v in res["by_person"].items():
        v["glitch_share"] = round(v["glitch_frames"] / v["frames"], 5)
    print(json.dumps(res, indent=1))
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
