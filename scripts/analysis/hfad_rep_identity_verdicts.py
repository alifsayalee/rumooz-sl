r"""Identity verdicts for person205 against HFAD, Hassan and each PSL-dictionary signer, from the face-shape numbers
written by hfad_rep_identity_face_body.py (reads results/analysis_hfad_rep/identity/face_identity.json only).

    .venv\Scripts\python -I scripts\analysis\hfad_rep_identity_verdicts.py

Statistic: median clip-pair face-shape distance between person205 and candidate X, in each of the 6 variants
(full / upper / inner point subsets x 2D frontal / 3D).
Criterion, fixed from people of known identity:
  S_max  = largest within-person median among the known persons (>= 5 clips: person205, HFAD, Hassan (also across
           his videos), 7 dictionary signer clusters, ST man, ST woman, 20 FDMSE signers).
  S_rob  = the same after dropping persons whose within-person median is > 2x the median of all within-person
           medians (an impure signer cluster would show up this way).
  rank   = X's position among all 39 candidate persons sorted by distance to person205.
  "different person (strong evidence)": in ALL 6 variants median > S and rank > 5 (at least 5 people known to be
           unrelated are closer: a constant Tasks-vs-legacy extractor offset alone cannot produce that, because it
           would push every legacy person away by a similar amount and the true match would stay nearest).
  "same person (strong evidence)": in ALL 6 variants median <= S and rank == 1 and the nearest-to-second gap larger
           than the median within-person spread.
  otherwise "cannot tell". Reported with S = S_max (strict) and S = S_rob.
Writes results/analysis_hfad_rep/identity/identity_verdicts.csv and identity_verdicts.json.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results" / "analysis_hfad_rep" / "identity"


def main():
    r = json.loads((OUT / "face_identity.json").read_text(encoding="utf-8"))
    V = r["variants"]
    thr = {}
    for k, v in V.items():
        same = v["candidates"]["same_person_known_medians"]
        med = float(np.median(list(same.values())))
        rob = {p: s for p, s in same.items() if s <= 2 * med}
        thr[k] = {"S_max": max(same.values()), "S_rob": max(rob.values()), "dropped": sorted(set(same) - set(rob)),
                  "within_median": med}
    cands = [p for p in V["full3d"]["candidates"]["person205_to"] if p in ("hfad", "hassan") or p.startswith("dict:")]
    rows, verdicts = [], {}
    for p in cands:
        row = {"candidate": p, "clips": V["full3d"]["candidates"]["person205_to"][p]["clips"]}
        for mode in ("S_max", "S_rob"):
            diff_ok, same_ok = True, True
            for k, v in V.items():
                t = v["candidates"]["person205_to"]
                m, rk = t[p]["median"], t[p]["rank"]
                order = sorted(t.values(), key=lambda x: x["median"])
                gap = order[1]["median"] - order[0]["median"]
                diff_ok &= (m > thr[k][mode]) and rk > 5
                same_ok &= (m <= thr[k][mode]) and rk == 1 and gap > thr[k]["within_median"]
                row[f"{k}_median"], row[f"{k}_rank"] = m, rk
            row[f"verdict_{mode}"] = ("different person (strong evidence)" if diff_ok else
                                      "same person (strong evidence)" if same_ok else "cannot tell")
        rows.append(row)
        verdicts[p] = {m: row[f"verdict_{m}"] for m in ("S_max", "S_rob")}
    with open(OUT / "identity_verdicts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "identity_verdicts.json").write_text(json.dumps({"thresholds": thr, "verdicts": verdicts}, indent=1))
    print(json.dumps(thr, indent=1))
    for p, v in verdicts.items():
        print(f"{p:28s} clips={rows[cands.index(p)]['clips']:3d}  strict: {v['S_max']:36s} robust: {v['S_rob']}")


if __name__ == "__main__":
    main()
