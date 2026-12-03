r"""How long is a sign inside a real sentence, against the same sign in the dictionary? (25 frames per second)

Real: the word pieces of data/manifests/psl_c_pieces.csv (ok rows, not mirrored). Dictionary: the sign segment
(sign_start..sign_end) of the clips of the same lemma in the stage B pack. Prints the ratio per word.

    .venv\Scripts\python -I scripts\analysis\psl_sent_d_sign_lengths.py
"""
import collections
import csv
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
pieces = collections.defaultdict(list)
for r in csv.DictReader(open(ROOT / "data/manifests/psl_c_pieces.csv", encoding="utf-8")):
    if r["ok"] == "1" and r["mirrored"] == "0":
        pieces[r["lemma"]].append(int(r["end"]) - int(r["start"]) + 1)

with np.load(ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz", allow_pickle=False) as z:
    keys = set(z.files)
    need = [k for k in ("lemma", "source", "sign_start", "sign_end", "segment_ok", "t_len", "n_frames", "length") if k in keys]
    d = {k: z[k] for k in need}
    print("pack arrays used:", need, "| all arrays:", sorted(keys)[:40])
lem = np.array([str(x) for x in d["lemma"]])
src = np.array([str(x) for x in d["source"]])
print("sources in the pack:", collections.Counter(src).most_common())
seg = d["sign_end"].astype(int) - d["sign_start"].astype(int) + 1
ok = d["segment_ok"].astype(bool) if "segment_ok" in d else np.ones(len(seg), bool)
is_dict = np.array([not s.startswith("cslr") for s in src])

rows = []
for w, ls in sorted(pieces.items()):
    m = (lem == w) & is_dict & ok
    if m.sum() == 0:
        continue
    rows.append((w, len(ls), st.median(ls), int(m.sum()), float(np.median(seg[m]))))
print(f"{'word':16s} pieces  real_median  dict_clips  dict_median  real/dict")
for w, n, rm, nd, dm in rows:
    print(f"{w:16s} {n:6d}  {rm:11.1f}  {nd:10d}  {dm:11.1f}  {rm / dm:9.2f}")
ratios = [rm / dm for _, _, rm, _, dm in rows]
print(f"words compared: {len(rows)} | ratio real / dictionary: median {st.median(ratios):.2f}, "
      f"min {min(ratios):.2f}, max {max(ratios):.2f} | all dictionary sign segments: median {np.median(seg[is_dict & ok]):.0f} frames"
      f" | all real pieces: median {st.median([x for v in pieces.values() for x in v]):.0f} frames")
