r"""Stage S split (PSL_SENTENCE_PLAN.md, Addendum 21, S.1): writes configs/psl_sent/s_split.json by the rule of
rumooz_ml/psl_sent/s_data.make_split (X twins; U = 30 % of the other usable sentences, drawn within each draft
length with seed 20261204, same-draft sentences together; T = the rest), with every sentence's id, group, label
(sign-list entries) and its clip keys in the stage-B pack.

    .venv\Scripts\python -I scripts\psl_sent\s_prepare.py [--points <psl_sent_b_points_v1.npz>] [--out <json>]

Reads only the small per-clip columns of the pack (key, source, and the time stamps for the 25 fps frame counts),
never the points. Deterministic: the same inputs give the same file. Prints the counts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rumooz_ml.psl_sent.c_compose import prepared_lengths  # noqa: E402
from rumooz_ml.psl_sent.s_data import (GLOSS_DRAFT, S_SPLIT, TWINS, fesf_clips, make_split, read_gloss,  # noqa: E402
                                       twin_ids)

PACK = "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
D_VOCAB = "configs/psl_sent/d_vocab.json"


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_split(gloss: str, twins: str, vocab: str, points: str) -> dict:
    tokens = json.loads(Path(vocab).read_text(encoding="utf-8"))["tokens"]
    with np.load(points, allow_pickle=False) as z:
        keys, src = z["key"], z["source"]
    clips = fesf_clips(keys, src)
    lengths = prepared_lengths(points)
    frames = {k: lengths[k] for v in clips.values() for k in v}
    doc = make_split(read_gloss(gloss), tokens, twin_ids(twins), clips, frames=frames)
    doc["inputs"] = {"gloss": {"file": Path(gloss).name, "sha256": sha256(gloss)},
                     "twins": {"file": Path(twins).name, "sha256": sha256(twins)},
                     "sign_list": {"file": Path(vocab).name, "sha256": sha256(vocab), "n_tokens": len(tokens)},
                     "points": {"file": Path(points).name, "sha256": sha256(points)}}
    return doc


def print_counts(doc: dict) -> None:
    c = doc["counts"]
    print(f"usable sentences: {c['usable']}")
    for g in ("T", "U", "X", "other"):
        x = c[g]
        extra = "" if g == "other" else (f", label signs {x['label_signs']} ({x['different_signs']} different), "
                                         f"label signs over all clips {x['label_signs_x_clips']}")
        print(f"  {g}: {x['sentences']} sentences, {x['clips']} clips{extra}")
    print(f"different signs of U that also occur in a T label: {c['U_signs_also_in_a_T_label']} "
          f"of {c['U']['different_signs']}")
    print(f"different signs of X that also occur in a T label: {c['X_signs_also_in_a_T_label']} "
          f"of {c['X']['different_signs']}")
    print(f"X by the same-draft rule (not twins themselves): {doc['x_by_same_draft']}")
    print(f"U per draft length: {json.dumps(doc['u_per_length'])}")
    fr = [f for s in doc["sentences"] if s["group"] == "T" for f in s.get("frames_25fps", [])]
    if fr:
        print(f"T clip lengths (25 fps frames): min {min(fr)}, median {int(np.median(fr))}, max {max(fr)}; "
              f"over 600: {sum(1 for f in fr if f > 600)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gloss", default=str(ROOT / GLOSS_DRAFT))
    ap.add_argument("--twins", default=str(ROOT / TWINS))
    ap.add_argument("--vocab", default=str(ROOT / D_VOCAB), help="the sign list (stage D)")
    ap.add_argument("--points", default=str(ROOT / PACK))
    ap.add_argument("--out", default=str(ROOT / S_SPLIT))
    a = ap.parse_args(argv)
    try:
        doc = build_split(a.gloss, a.twins, a.vocab, a.points)
    except ValueError as e:
        print(f"REFUSED: {e}", flush=True)
        return 2
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print_counts(doc)
    print(f"wrote {out} (sha256 {sha256(out)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
