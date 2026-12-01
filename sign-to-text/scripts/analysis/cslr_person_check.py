r"""CSLRPSL2024: does the sample number of a clip (S<sentence><sample>) name the same PERSON in every sentence?

Points only. Per clip a face-shape vector: face-mesh x, y of the frames where the face is found, centred on the
face, scaled by the distance between the outer eye corners, rotated so the eyes are level, median over frames.
Then: are two clips with the same sample number (different sentences) closer than two clips with different
sample numbers? Reported as AUC (0.5 = no relation, 1.0 = the number is the person) and as nearest-neighbour hits.
Also a body vector (shoulder width / torso length and similar) as a second look when faces are covered.

    .venv\Scripts\python -I scripts\analysis\cslr_person_check.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
clips = list(csv.DictReader(open(ROOT / "data/manifests/cslrpsl2024_clips.csv", encoding="utf-8")))
clips = [c for c in clips if c["sample_no"]]
EYE_L, EYE_R = 33, 263     # outer eye corners in the face mesh


def face_vec(lm, w, h):
    f = lm[:, 75:, :2].astype(np.float32) * np.array([w, h], np.float32)
    ok = np.isfinite(f[:, 0, 0])
    if ok.sum() < 5:
        return None
    f = f[ok]
    c = f.mean(axis=1, keepdims=True)
    f = f - c
    d = f[:, EYE_R] - f[:, EYE_L]
    s = np.linalg.norm(d, axis=1)
    ang = np.arctan2(d[:, 1], d[:, 0])
    cs, sn = np.cos(-ang), np.sin(-ang)
    x = f[..., 0] * cs[:, None] - f[..., 1] * sn[:, None]
    y = f[..., 0] * sn[:, None] + f[..., 1] * cs[:, None]
    v = np.stack([x, y], -1) / s[:, None, None]
    return np.median(v, axis=0).ravel()


def body_vec(lm, w, h):
    p = lm[:, :33, :2].astype(np.float32) * np.array([w, h], np.float32)
    sh = np.linalg.norm(p[:, 11] - p[:, 12], axis=1)
    eye = np.linalg.norm(p[:, 2] - p[:, 5], axis=1)
    nose_sh = np.linalg.norm(p[:, 0] - (p[:, 11] + p[:, 12]) / 2, axis=1)
    ear = np.linalg.norm(p[:, 7] - p[:, 8], axis=1)
    v = np.stack([eye / sh, nose_sh / sh, ear / sh], 1)
    return np.nanmedian(v, axis=0)


F, B, meta = [], [], []
for c in clips:
    z = np.load(ROOT / c["npz_path"], allow_pickle=False)
    lm = z["lm"]
    w, h = int(c["width"]), int(c["height"])
    F.append(face_vec(lm, w, h))
    B.append(body_vec(lm, w, h))
    meta.append((c["sentence_no"], c["sample_no"]))
has_face = np.array([f is not None for f in F])
print("clips", len(clips), "with a face", int(has_face.sum()))


def auc(vecs, mask):
    idx = np.where(mask)[0]
    V = np.stack([vecs[i] for i in idx])
    V = (V - V.mean(0)) / (V.std(0) + 1e-9)
    D = np.linalg.norm(V[:, None] - V[None], axis=-1)
    same, diff, hits, n = [], [], 0, 0
    for a in range(len(idx)):
        sa, pa = meta[idx[a]]
        other = [b for b in range(len(idx)) if meta[idx[b]][0] != sa]
        if not other:
            continue
        nb = min(other, key=lambda b: D[a, b])
        n += 1
        hits += meta[idx[nb]][1] == pa
        for b in other:
            (same if meta[idx[b]][1] == pa else diff).append(D[a, b])
    same, diff = np.array(same), np.array(diff)
    rng = np.random.default_rng(0)
    ds = rng.choice(diff, size=min(len(diff), 200000), replace=False)
    ss = rng.choice(same, size=min(len(same), 20000), replace=False)
    a = float((ss[:, None] < ds[None, :2000]).mean())
    return a, hits / max(n, 1), float(np.median(same)), float(np.median(diff)), len(same)


for name, vecs, mask in (("face", F, has_face), ("body", B, np.ones(len(clips), bool))):
    a, nn, ms, md, k = auc(vecs, mask)
    print(f"{name}: AUC {a:.3f}; nearest clip from another sentence has the same sample number in {nn:.1%} of cases "
          f"(chance about {1 / 60:.1%}); median distance same number {ms:.2f}, different number {md:.2f}; same pairs {k}")
out = {"clips": len(clips), "with_face": int(has_face.sum())}
(ROOT / "results/psl_sent").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ROOT / "results/psl_sent/cslr_person_check.json", "w"))
