"""Second pass over the raw zip: how sudden are the collapses, and how often are face / hands found overall vs in bad frames."""
import json
import sys
import zipfile

import numpy as np

z = zipfile.ZipFile(sys.argv[1])
infos = sorted((i for i in z.infolist() if i.filename.endswith(".json")), key=lambda i: i.filename)
tot = 0
found_all = np.zeros(3)
found_bad = np.zeros(3)
n_bad = 0
runs = []  # (len, pre, post, min)
n_lt10 = n_lt25 = 0
face_ok_bad = 0
clips_sudden = set()
for info in infos:
    d = json.loads(z.read(info))
    w, h = d["metadata"]["size"]["width"], d["metadata"]["size"]["height"]
    fr = d["frames"]
    T = len(fr)
    tot += T
    sh = np.array([[[f["pose_landmarks"][i]["x"] * w, f["pose_landmarks"][i]["y"] * h] for i in (11, 12)] if f.get("pose_landmarks") else [[np.nan] * 2] * 2 for f in fr])
    fnd = np.array([[bool(f.get("face_landmarks")), bool(f.get("left_hand_landmarks")), bool(f.get("right_hand_landmarks"))] for f in fr])
    fw = np.array([np.hypot((f["face_landmarks"][234]["x"] - f["face_landmarks"][454]["x"]) * w, (f["face_landmarks"][234]["y"] - f["face_landmarks"][454]["y"]) * h)
                   if f.get("face_landmarks") else np.nan for f in fr])
    fmed = np.nanmedian(fw)
    sw = np.linalg.norm(sh[:, 0] - sh[:, 1], axis=1)
    ratio = sw / np.nanmedian(sw)
    bad = np.isfinite(ratio) & (ratio < 0.5)
    found_all += fnd.sum(0)
    found_bad += fnd[bad].sum(0)
    n_bad += int(bad.sum())
    n_lt10 += int((ratio < 0.10).sum())
    n_lt25 += int((ratio < 0.25).sum())
    face_ok_bad += int((bad & np.isfinite(fw) & (fw / fmed >= 0.9) & (fw / fmed <= 1.1)).sum())
    idx = np.flatnonzero(bad)
    if len(idx):
        for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            pre = ratio[r[0] - 1] if r[0] > 0 else np.nan
            post = ratio[r[-1] + 1] if r[-1] < T - 1 else np.nan
            runs.append((len(r), pre, post, ratio[r].min()))
            if len(r) <= 2 and pre >= 0.8 and post >= 0.8:
                clips_sudden.add(info.filename)
runs = np.array(runs)
sudden = (runs[:, 0] <= 2) & (runs[:, 1] >= 0.8) & (runs[:, 2] >= 0.8)
one_step = (runs[:, 1] >= 0.8) & (runs[:, 3] < 0.25) & (runs[:, 0] == 1)
print(json.dumps({
    "frames": tot, "bad_frames": n_bad, "runs": int(len(runs)),
    "found_rate_all_frames face/left/right": [round(float(x), 4) for x in found_all / tot],
    "found_rate_bad_frames face/left/right": [round(float(x), 4) for x in found_bad / n_bad],
    "bad frames with face found": int(found_bad[0]),
    "bad frames with face found AND face width within 10% of the clip median": face_ok_bad,
    "frames with shoulder width under 25% of median": n_lt25, "under 10%": n_lt10,
    "runs of 1-2 frames with >=80% width on the frame before AND after": int(sudden.sum()),
    "frames in those runs": int(runs[sudden, 0].sum()),
    "clips with at least one such run": len(clips_sudden),
    "single frames that drop from >=80% to <25% in one step": int(one_step.sum()),
    "run length counts": {int(k): int((runs[:, 0] == k).sum()) for k in np.unique(runs[:, 0])},
}, indent=1))
