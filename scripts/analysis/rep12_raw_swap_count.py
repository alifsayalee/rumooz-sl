"""Count frames with swapped shoulders, and collapsed shoulders, straight from the maintainer's raw JSON zip.
Reads nothing of ours (same idea as rep12_raw_glitch_count.py). Points only; no model.

Per file (one clip):
  side(t)   = sign of x(pose 11, left shoulder) - x(pose 12, right shoulder), in pixels;
  usual     = the side most frames of the clip have;
  swapped   = a frame with a pose whose side is not the usual one;
  collapsed = shoulder width under half of the clip's median (the 23 Nov definition);
  bad       = collapsed or swapped.
Also, in swapped frames that are not collapsed: is the face found, and does it keep its usual left-right order
(face points 234 and 454)?

usage: python -I rep12_raw_swap_count.py <zip> <out json>
"""
import json
import sys
import zipfile
from collections import Counter

import numpy as np

zpath, out = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(zpath)
infos = sorted((i for i in z.infolist() if i.filename.endswith(".json")), key=lambda i: i.filename)
tot = Counter()
runlen = Counter()
examples = []
for info in infos:
    d = json.loads(z.read(info))
    w, h = d["metadata"]["size"]["width"], d["metadata"]["size"]["height"]
    fr = d["frames"]
    n = len(fr)
    sh = np.full((n, 2, 2), np.nan)
    face = np.full((n, 2), np.nan)
    for t, f in enumerate(fr):
        p = f.get("pose_landmarks") or []
        if p:
            sh[t] = [[p[11]["x"] * w, p[11]["y"] * h], [p[12]["x"] * w, p[12]["y"] * h]]
        fl = f.get("face_landmarks") or []
        if fl:
            face[t] = [fl[234]["x"] * w, fl[454]["x"] * w]
    has = np.isfinite(sh[:, 0, 0])
    sw = np.linalg.norm(sh[:, 0] - sh[:, 1], axis=1)
    med = np.nanmedian(sw)
    collapsed = has & (sw < 0.5 * med)
    side = np.sign(sh[:, 0, 0] - sh[:, 1, 0])
    usual = 1.0 if (side[has] > 0).sum() >= (side[has] < 0).sum() else -1.0
    swapped = has & (side == -usual)
    bad = collapsed | swapped
    fside = np.sign(face[:, 1] - face[:, 0])
    fok = np.isfinite(fside)
    good = has & ~bad
    fusual = 1.0 if (fside[fok & good] > 0).sum() >= (fside[fok & good] < 0).sum() else -1.0
    only = swapped & ~collapsed
    tot["files"] += 1
    tot["frames"] += n
    tot["collapsed"] += int(collapsed.sum())
    tot["swapped"] += int(swapped.sum())
    tot["swapped_not_collapsed"] += int(only.sum())
    tot["bad"] += int(bad.sum())
    tot["files_with_swapped"] += int(swapped.any())
    tot["files_with_bad"] += int(bad.any())
    tot["usual_side_plus"] += int(usual > 0)
    tot["swapped_not_collapsed_face_found"] += int((only & fok).sum())
    tot["swapped_not_collapsed_face_usual_order"] += int((only & fok & (fside == fusual)).sum())
    idx = np.flatnonzero(bad)
    if len(idx):
        for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            k = len(r)
            tot["bad_runs"] += 1
            tot["longest_bad_run"] = max(tot["longest_bad_run"], k)
            runlen["1" if k == 1 else "2-5" if k <= 5 else "6-15" if k <= 15 else "16+"] += 1
            if only[r].sum() >= 5:
                examples.append({"file": info.filename, "first_bad_frame": int(r[0]), "last_bad_frame": int(r[-1]),
                                 "swapped_frames": [int(t) for t in r if swapped[t]],
                                 "x_left_minus_x_right_px_before_in_after": [
                                     round(float(sh[max(r[0] - 1, 0), 0, 0] - sh[max(r[0] - 1, 0), 1, 0]), 1),
                                     round(float(np.median(sh[r, 0, 0] - sh[r, 1, 0])), 1),
                                     round(float(sh[min(r[-1] + 1, n - 1), 0, 0] - sh[min(r[-1] + 1, n - 1), 1, 0]), 1)]})
res = {"zip": zpath.replace("\\", "/").split("/")[-1], **{k: int(v) for k, v in tot.items()},
       "bad_run_lengths": dict(runlen), "runs_with_5_or_more_swapped_frames": examples}
open(out, "w", encoding="utf-8").write(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: v for k, v in res.items() if k != "runs_with_5_or_more_swapped_frames"}, indent=1))
print("runs with >= 5 swapped frames:", len(examples))
for e in examples[:12]:
    print(" ", e["file"].split("_person")[0], e["first_bad_frame"], e["last_bad_frame"], e["x_left_minus_x_right_px_before_in_after"])
