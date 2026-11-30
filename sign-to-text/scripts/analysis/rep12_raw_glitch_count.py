"""Count pose glitches (collapsed shoulders) straight from the maintainer's raw JSON zip. Reads nothing of ours.

usage: python -I glitch_raw.py <zip> <out_prefix>
"""
import csv
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

zpath, out = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(zpath)
infos = sorted((i for i in z.infolist() if i.filename.endswith(".json")), key=lambda i: i.filename)


def pts(lst, idx, w, h):
    if not lst:
        return np.full((len(idx), 2), np.nan)
    return np.array([[lst[i]["x"] * w, lst[i]["y"] * h] for i in idx], dtype=np.float64)


rows = []
tot_frames = 0
bad_clips = 0
models = set()
sizes = set()
per_clip = []
for info in infos:
    d = json.loads(z.read(info))
    w, h = d["metadata"]["size"]["width"], d["metadata"]["size"]["height"]
    models.add(d["metadata"]["model"])
    sizes.add((w, h))
    fr = d["frames"]
    T = len(fr)
    tot_frames += T
    allp = np.full((T, 33, 2), np.nan)
    vis = np.full((T, 2), np.nan)
    pres = np.full((T, 2), np.nan)
    face = np.full((T, 2, 2), np.nan)
    wsh = np.full((T, 2, 3), np.nan)
    hands = np.zeros((T, 2), dtype=bool)
    ts = np.zeros(T)
    for t, f in enumerate(fr):
        ts[t] = f["timestamp_ms"]
        p = f.get("pose_landmarks") or []
        if p:
            allp[t] = pts(p, range(33), w, h)
            vis[t] = [p[11]["visibility"], p[12]["visibility"]]
            pres[t] = [p[11]["presence"], p[12]["presence"]]
        fl = f.get("face_landmarks") or []
        if fl:
            face[t] = pts(fl, (234, 454), w, h)
        pw = f.get("pose_world_landmarks") or []
        if pw:
            wsh[t] = [[pw[i]["x"], pw[i]["y"], pw[i]["z"]] for i in (11, 12)]
        hands[t] = [bool(f.get("left_hand_landmarks")), bool(f.get("right_hand_landmarks"))]
    sw = np.linalg.norm(allp[:, 11] - allp[:, 12], axis=1)
    med = np.nanmedian(sw)
    bad = np.isfinite(sw) & (sw < 0.5 * med)
    fw = np.linalg.norm(face[:, 0] - face[:, 1], axis=1)
    fmed = np.nanmedian(fw)
    wsw = np.linalg.norm(wsh[:, 0] - wsh[:, 1], axis=1)
    wmed = np.nanmedian(wsw)
    hipw = np.linalg.norm(allp[:, 23] - allp[:, 24], axis=1)
    hmed = np.nanmedian(hipw)
    mid = allp[:, [11, 12]].mean(axis=1)
    midmed = np.nanmedian(mid, axis=0)
    nose = allp[:, 0]
    nosemed = np.nanmedian(nose, axis=0)
    per_clip.append((info.filename, T, int(bad.sum()), float(np.nanmin(sw) / med)))
    if bad.any():
        bad_clips += 1
        idx = np.flatnonzero(bad)
        # runs of consecutive bad frames
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        run_len = {int(i): len(r) for r in runs for i in r}
        for t in idx:
            rows.append({
                "file": Path(info.filename).name, "frame": int(t), "n_frames": T, "timestamp_ms": int(ts[t]),
                "pos_in_clip": round(t / max(T - 1, 1), 3), "run_len": run_len[int(t)],
                "sw_ratio": round(float(sw[t] / med), 3),
                "face_w_ratio": round(float(fw[t] / fmed), 3) if np.isfinite(fw[t]) else "",
                "hip_w_ratio": round(float(hipw[t] / hmed), 3),
                "world_sw_ratio": round(float(wsw[t] / wmed), 3) if np.isfinite(wsw[t]) else "",
                "sh_mid_shift_in_sw": round(float(np.linalg.norm(mid[t] - midmed) / med), 3),
                "nose_shift_in_sw": round(float(np.linalg.norm(nose[t] - nosemed) / med), 3),
                "vis_l": round(float(vis[t, 0]), 3), "vis_r": round(float(vis[t, 1]), 3),
                "pres_l": round(float(pres[t, 0]), 3), "pres_r": round(float(pres[t, 1]), 3),
                "left_hand_found": int(hands[t, 0]), "right_hand_found": int(hands[t, 1]),
                "prev_ok": int(t > 0 and not bad[t - 1]), "next_ok": int(t < T - 1 and not bad[t + 1]),
                "med_vis_clip": round(float(np.nanmedian(vis)), 3), "med_pres_clip": round(float(np.nanmedian(pres)), 3),
            })

with open(out + "_bad_frames.csv", "w", newline="", encoding="utf-8") as f:
    if rows:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def q(key):
    v = np.array([r[key] for r in rows if r[key] != ""], dtype=float)
    return {"n": int(len(v)), "min": round(float(v.min()), 3), "p25": round(float(np.percentile(v, 25)), 3),
            "median": round(float(np.median(v)), 3), "p75": round(float(np.percentile(v, 75)), 3), "max": round(float(v.max()), 3)} if len(v) else {}


summ = {"zip": Path(zpath).name, "json_files": len(infos), "models": sorted(models), "sizes": sorted(sizes),
        "frames": tot_frames, "bad_frames": len(rows), "bad_clips": bad_clips,
        "bad_frame_pct": round(100 * len(rows) / tot_frames, 3)}
if rows:
    rl = np.array([r["run_len"] for r in rows])
    n_runs = sum(1.0 / r["run_len"] for r in rows)
    summ.update({
        "runs": int(round(n_runs)), "run_len_max": int(rl.max()),
        "frames_in_runs_of_1": int((rl == 1).sum()), "frames_in_runs_of_2": int((rl == 2).sum()), "frames_in_runs_ge3": int((rl >= 3).sum()),
        "frame0_bad": int(sum(r["frame"] == 0 for r in rows)),
        "pos_in_clip": q("pos_in_clip"), "sw_ratio": q("sw_ratio"), "face_w_ratio": q("face_w_ratio"), "hip_w_ratio": q("hip_w_ratio"),
        "world_sw_ratio": q("world_sw_ratio"), "sh_mid_shift_in_sw": q("sh_mid_shift_in_sw"), "nose_shift_in_sw": q("nose_shift_in_sw"),
        "vis_l": q("vis_l"), "vis_r": q("vis_r"), "pres_l": q("pres_l"), "pres_r": q("pres_r"),
        "right_hand_found_share": round(float(np.mean([r["right_hand_found"] for r in rows])), 3),
        "left_hand_found_share": round(float(np.mean([r["left_hand_found"] for r in rows])), 3),
    })
    worst = sorted(per_clip, key=lambda c: (-c[2], c[3]))[:10]
    summ["most_bad_frames"] = [{"file": Path(c[0]).name, "frames": c[1], "bad": c[2], "min_ratio": round(c[3], 3)} for c in worst]
json.dump(summ, open(out + "_summary.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(summ, indent=1))
