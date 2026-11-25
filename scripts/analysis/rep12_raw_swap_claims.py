"""Check, from the maintainer's raw JSON zip, the two statements of the 25 Nov follow-up note that the first raw
count did not cover. Points only; no model.

 A. "The collapsed frames are the moments where the two sides cross": how many collapsed frames sit in a run of bad
    frames that also holds a swapped frame, and how many collapsed runs have neighbours on opposite sides.
 B. "... and the arms with it": in swapped frames that are not collapsed, is the pose LEFT elbow / wrist nearer to
    where the RIGHT one was in the last good frame than to where the left one was (and the same for the right)?
    Only frames where the two points were at least half a shoulder width apart in that last good frame are compared.

Definitions as scripts/analysis/rep12_raw_swap_count.py.

usage: python -I rep12_raw_swap_claims.py <zip> <out json>
"""
import json
import sys
import zipfile
from collections import Counter

import numpy as np

zpath, out = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(zpath)
infos = sorted((i for i in z.infolist() if i.filename.endswith(".json")), key=lambda i: i.filename)
PTS = [11, 12, 13, 14, 15, 16]          # shoulders, elbows, wrists (left, right)
c = Counter()
for info in infos:
    d = json.loads(z.read(info))
    w, h = d["metadata"]["size"]["width"], d["metadata"]["size"]["height"]
    fr = d["frames"]
    n = len(fr)
    p = np.full((n, 6, 2), np.nan)
    for t, f in enumerate(fr):
        pl = f.get("pose_landmarks") or []
        if pl:
            p[t] = [[pl[i]["x"] * w, pl[i]["y"] * h] for i in PTS]
    has = np.isfinite(p[:, 0, 0])
    sw = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
    med = np.nanmedian(sw)
    collapsed = has & (sw < 0.5 * med)
    side = np.sign(p[:, 0, 0] - p[:, 1, 0])
    usual = 1.0 if (side[has] > 0).sum() >= (side[has] < 0).sum() else -1.0
    swapped = has & (side == -usual)
    bad = collapsed | swapped
    good = has & ~bad
    # A
    idx = np.flatnonzero(bad)
    if len(idx):
        for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            nc = int(collapsed[r].sum())
            c["collapsed_frames"] += nc
            if swapped[r].any():
                c["collapsed_frames_in_a_run_with_a_swapped_frame"] += nc
                c["bad_runs_with_a_swapped_frame"] += 1
            else:
                c["collapsed_frames_in_a_run_with_no_swapped_frame"] += nc
                c["bad_runs_with_no_swapped_frame"] += 1
            c["bad_runs"] += 1
    c["collapsed_and_swapped_frames"] += int((collapsed & swapped).sum())
    # collapsed-only runs whose two neighbours are on opposite sides
    cidx = np.flatnonzero(collapsed)
    if len(cidx):
        for r in np.split(cidx, np.flatnonzero(np.diff(cidx) > 1) + 1):
            a, b = r[0] - 1, r[-1] + 1
            c["collapsed_runs"] += 1
            if a >= 0 and b < n and has[a] and has[b]:
                c["collapsed_runs_with_both_neighbours"] += 1
                c["collapsed_runs_neighbours_on_opposite_sides"] += int(side[a] != side[b])
    # B
    for t in np.flatnonzero(swapped & ~collapsed):
        prev = np.flatnonzero(good[:t])
        if len(prev) == 0:
            c["swapped_only_frames_with_no_good_frame_before"] += 1
            continue
        g = prev[-1]
        for name, li, ri in (("elbow", 2, 3), ("wrist", 4, 5)):
            if np.linalg.norm(p[g, li] - p[g, ri]) < 0.5 * med:
                c[f"{name}_too_close_to_tell"] += 1
                continue
            for lab, cur, own, other in (("left", li, li, ri), ("right", ri, ri, li)):
                c[f"{name}_{lab}_compared"] += 1
                c[f"{name}_{lab}_nearer_to_the_other_side"] += int(
                    np.linalg.norm(p[t, cur] - p[g, other]) < np.linalg.norm(p[t, cur] - p[g, own]))
res = {k: int(v) for k, v in sorted(c.items())}
open(out, "w", encoding="utf-8").write(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
