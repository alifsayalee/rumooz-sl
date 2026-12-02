r"""Stage B record: dictionary videos whose points are identical (the site lists one recording under two entries).

    .venv\Scripts\python -I scripts\psl_sent\b_identical_videos.py

Reads the pack, writes configs/psl_sent/b_identical_videos.csv (one row per group of identical videos) and prints
which test-5 items have such a twin. It changes nothing in the pack or the lists; the plan (Addendum 8) says how
the twins are treated.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
OUT = ROOT / "configs/psl_sent/b_identical_videos.csv"
TEST5 = ROOT / "configs/psl_sent/b_folds/b_test5.json"


def main() -> int:
    z = np.load(PACK, allow_pickle=False)
    xy, off, key, src, lemma = z["xy"], z["offsets"], z["key"], z["source"], z["lemma"]
    by = collections.defaultdict(list)
    for i in range(len(key)):
        a = np.ascontiguousarray(xy[off[i]:off[i + 1]])
        by[hashlib.sha1(a.tobytes()).hexdigest()].append(i)
    groups: dict[tuple, set] = {}
    for v in by.values():
        if len(v) > 1:
            vids = tuple(sorted({str(key[i]).split("#")[0] for i in v}))
            groups.setdefault(vids, set()).update(str(lemma[i]) for i in v)
    rows = [{"videos": " | ".join(p), "lemmas": " | ".join(sorted(l)), "same_lemma": int(len(l) == 1)}
            for p, l in sorted(groups.items())]
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["videos", "lemmas", "same_lemma"])
        w.writeheader()
        w.writerows(rows)
    twins = {x for p in groups for x in p}
    t5 = json.loads(TEST5.read_text(encoding="utf-8"))
    hit = sorted(i["clip_id"] for i in t5["items"] if i["group"] in twins)
    print(f"clips {len(key)}; groups of identical videos {len(rows)} (same lemma {sum(r['same_lemma'] for r in rows)}, "
          f"different lemmas {sum(1 - r['same_lemma'] for r in rows)}); sources "
          f"{dict(collections.Counter(str(src[i]) for v in by.values() if len(v) > 1 for i in v))}")
    print(f"test-5 items with an identical twin: {len(hit)} {hit}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
