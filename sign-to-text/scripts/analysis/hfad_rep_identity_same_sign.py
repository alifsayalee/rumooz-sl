r"""person205 same-sign review against our TRAINING form (PSL dictionary take 1) and against HFAD, for all 100 words.
The flags below are Claude's own calls from looking at data/qc/hfad_rep/identity/review/review_01..25.png
(made by hfad_rep_identity_review_sheets.py). Reviewer is not PSL-fluent. Path distances (review_distances.csv) are
only a second opinion and are merged here; disagreements are listed.

    .venv\Scripts\python -I scripts\analysis\hfad_rep_identity_same_sign.py

Flags: same | variant (same meaning, visibly different place, movement, hands or height) | different (looks like
another sign). Writes results/analysis_hfad_rep/identity/p205_same_sign.csv and p205_same_sign_summary.json.
Proposed person205 clean subset rule: flag_vs_dictionary == "same".
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "analysis_hfad_rep" / "identity"

S, V, D = "same", "variant", "different"
# word_id: (flag vs dictionary, flag vs HFAD, reason)
FLAGS = {
    "162": (V, S, "flat hand moves forward at head height; dictionary hand goes from the head side down to the chest"),
    "421": (S, S, ""),
    "435": (S, S, "weak evidence: person205 hands rarely detected"),
    "761": (V, S, "first raises the open hand above the head (as HFAD); dictionary keeps it at chin/chest"),
    "742": (S, S, ""),
    "2857": (V, S, "two-handed horns, then an extra two-handed part at the chest; dictionary one hand at the forehead"),
    "2863": (S, S, ""),
    "2861": (V, V, "same two paws but at the upper chest; dictionary at the waist; HFAD holds the hands out to its left"),
    "4124": (S, S, ""),
    "4123": (S, S, ""),
    "4106": (D, S, "hand at chest then raised open beside the head (as HFAD); dictionary fist stays on the chest"),
    "4092": (V, S, "one-handed (face then chest); dictionary two-handed circle at the chest"),
    "1306": (V, S, "adds a writing movement at the chest; dictionary only near face/shoulder"),
    "1307": (V, S, "held at temple height beside the head; dictionary chin then shoulder"),
    "1313": (V, S, "adds a two-handed part at the chest before the face part; dictionary one-handed"),
    "1317": (S, S, ""),
    "7764": (V, S, "draws on a raised left palm at the left shoulder; dictionary hand moves out to the right side"),
    "1303": (S, S, ""),
    "1273": (V, S, "order reversed: open book at the chest first, then hand at the head side"),
    "1278": (V, S, "only the right hand goes to the head; dictionary both hands at the head"),
    "1281": (S, S, ""),
    "1288": (S, S, ""),
    "7387": (V, S, "ends higher, beside the head; dictionary ends at the shoulder"),
    "1289": (S, S, ""),
    "3862": (V, S, "hand crosses to the left side of the face; dictionary stays on the right side"),
    "3622": (V, S, "adds a two-handed part at the chest after the face part (dictionary take 1 ends after the face part)"),
    "2943": (V, S, "starts with the hand raised beside the head before tapping the palm"),
    "1015": (V, S, "adds a two-handed open-book part at the chest"),
    "1052": (S, S, "weak evidence: two-handed chest part not detected"),
    "4072": (S, S, ""),
    "4079": (S, S, "weak evidence: left hand not detected"),
    "4043": (V, S, "no raise to the head; starts with both hands near the chin"),
    "6006": (V, V, "held higher and further out, beside the head; dictionary at chin height; HFAD at the chest"),
    "8032": (V, V, "held out at head height; dictionary near the face at shoulder height; HFAD at the shoulder"),
    "7426": (V, V, "held further out to the side"),
    "8033": (V, S, "held at the chest pointing sideways; dictionary raised beside the head"),
    "7708": (S, S, ""),
    "7378": (V, V, "held above the head; dictionary and HFAD at chin/face"),
    "7598": (V, V, "held lower, at shoulder height; dictionary and HFAD at face height"),
    "3702": (S, S, ""),
    "3719": (V, S, "two-handed at the chest (index on the left hand); dictionary one hand at the chin"),
    "1435": (S, S, ""),
    "1436": (S, S, ""),
    "1437": (V, S, "adds a two-handed part at the left shoulder (right hand against the raised left hand)"),
    "1442": (S, S, ""),
    "1446": (S, S, ""),
    "1448": (S, S, ""),
    "1450": (V, S, "hand at chin/neck; dictionary at the forehead"),
    "1451": (S, S, ""),
    "1608": (S, S, ""),
    "1728": (S, S, ""),
    "1696": (S, S, ""),
    "1732": (V, V, "cradle part one-handed (left hand stays at rest)"),
    "1622": (V, V, "cradle part one-handed (left hand stays at rest)"),
    "1606": (V, V, "second part drops to the waist; dictionary raises the hand above the head; HFAD at chest side"),
    "1650": (V, V, "second part drops to the waist; dictionary raises the hand above the head; HFAD at chest side"),
    "1670": (S, S, ""),
    "1745": (S, S, ""),
    "4113": (V, S, "adds a raised hand beside the head after the chest part"),
    "4386": (V, V, "held further out at the side"),
    "4391": (S, S, ""),
    "4387": (S, S, ""),
    "4324": (D, S, "one hand raised beside the head (as HFAD); dictionary two hands palms-up at the chest"),
    "7483": (V, V, "lower: chest to waist; dictionary shoulder to chest"),
    "1157": (S, S, ""),
    "8041": (V, V, "held at the chest; dictionary and HFAD at chin/shoulder"),
    "1175": (S, S, ""),
    "1199": (D, V, "no face part, two hands circle at the waist; dictionary hand at the face then across the chest"),
    "1193": (S, S, ""),
    "8043": (V, V, "held at the chest; dictionary at chin/face; HFAD at the shoulder"),
    "1176": (V, V, "flat hand stays at the chest; dictionary rises above the head; HFAD vertical at the shoulder"),
    "1160": (S, S, ""),
    "1178": (V, S, "adds a raised hand beside the head after the two-handed part"),
    "1162": (S, S, ""),
    "1173": (S, S, ""),
    "248": (V, S, "fingers point down at the waist; dictionary flat bent hand"),
    "4909": (V, V, "at shoulder/chest; dictionary beckons at the face; HFAD starts with the arm raised high"),
    "5059": (V, S, "ends with the hand raised at the shoulder, fingers up; dictionary flat hand moves forward at chest"),
    "5058": (S, S, ""),
    "5071": (S, S, ""),
    "5322": (S, S, ""),
    "8102": (S, S, ""),
    "5314": (D, V, "two-handed walking at chest/waist; dictionary one hand raised over the head then swept forward"),
    "5312": (V, D, "hand raised beside the head only, no final two-handed part at the waist; HFAD hand at its opposite "
                   "shoulder with the body turned"),
    "4981": (V, S, "held out at the side at shoulder height; dictionary at the chin"),
    "5124": (S, S, ""),
    "8046": (V, S, "hands stay at hip level; dictionary raised to mid-chest"),
    "8037": (S, S, ""),
    "5751": (S, S, ""),
    "5558": (V, S, "moves out to the side; dictionary stays at the chest"),
    "5539": (S, S, ""),
    "5456": (S, S, ""),
    "5478": (V, V, "no two-handed raise at the head; hands poorly detected, seen one at a time near face/shoulder; "
                   "HFAD crosses the hands at the chest"),
    "5990": (D, S, "one hand at the head (as HFAD); dictionary two hands at the chest"),
    "5937": (V, D, "after the chin goes forward-down at the chest; dictionary goes up to the shoulder side; HFAD body "
                   "turned, hand to its left"),
    "4380": (V, V, "right hand sweeps wide to the side and ends with both hands low"),
    "600": (S, S, ""),
    "8060": (V, S, "roof made at chin height, no walls; dictionary roof above the head then walls"),
    "3957": (V, V, "fingers stay at the left chest/wrist, no raise to the head; HFAD circles at the chest centre"),
    "1715": (S, S, ""),
}


def main():
    pairs = list(csv.DictReader(open(ROOT / "configs/test_pairs_100.csv", encoding="utf-8")))
    dist = {r["word_id"]: r for r in csv.DictReader(open(OUT / "review_distances.csv", encoding="utf-8"))}
    sub = json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8"))
    clean, full = set(sub["clean"]), set(sub["full"])
    assert set(FLAGS) == {r["word_id"] for r in pairs}, set(FLAGS) ^ {r["word_id"] for r in pairs}
    rows = []
    for r in pairs:
        w = r["word_id"]
        fd, fh, why = FLAGS[w]
        rows.append({"word_id": w, "english_label": r["english_label"], "hfad_gloss": r["hfad_gloss"],
                     "flag_vs_dictionary": fd, "flag_vs_hfad": fh, "reason": why,
                     "path_dist_vs_dictionary": dist[w]["path_p205_vs_dict_take1"],
                     "path_dist_vs_hfad": dist[w]["path_p205_vs_hfad"],
                     "hfad_clean": int(w in clean), "hfad_full": int(w in full)})
    with open(OUT / "p205_same_sign.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    def num(x):
        return float(x) if x not in ("", None) else None
    # eye vs distance disagreements (distance bands from Signer_Variation_Findings: different signs >= 0.40,
    # same person twice <= 0.17; framing-matched measure)
    dis = []
    for r in rows:
        d = num(r["path_dist_vs_dictionary"])
        if d is None:
            dis.append((r["word_id"], r["english_label"], r["flag_vs_dictionary"], "no distance"))
        elif r["flag_vs_dictionary"] == S and d > 0.40:
            dis.append((r["word_id"], r["english_label"], S, f"distance {d:.2f} > 0.40"))
        elif r["flag_vs_dictionary"] != S and d <= 0.20:
            dis.append((r["word_id"], r["english_label"], r["flag_vs_dictionary"], f"distance {d:.2f} <= 0.20"))
    p_clean = [r["word_id"] for r in rows if r["flag_vs_dictionary"] == S]
    summ = {"reviewer_note": "Claude, not PSL-fluent; calls from skeleton drawings only",
            "count_vs_dictionary": dict(Counter(r["flag_vs_dictionary"] for r in rows)),
            "count_vs_hfad": dict(Counter(r["flag_vs_hfad"] for r in rows)),
            "eye_vs_distance_disagreements_vs_dictionary": dis,
            "proposed_person205_clean_rule": "flag_vs_dictionary == same",
            "proposed_person205_clean": p_clean, "proposed_person205_clean_size": len(p_clean),
            "overlap_with_hfad_clean": len(set(p_clean) & clean),
            "hfad_clean_words_not_same_for_person205": [f"{r['word_id']}:{r['english_label']}:{r['flag_vs_dictionary']}"
                                                        for r in rows if r["hfad_clean"] and r["flag_vs_dictionary"] != S]}
    (OUT / "p205_same_sign_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
