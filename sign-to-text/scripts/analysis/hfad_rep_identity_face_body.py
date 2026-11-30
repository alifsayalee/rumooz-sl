r"""Q-A: is HFAD-replication signer person205 the same person as our HFAD test signer? Descriptive geometry only
(no model, no recognition). numpy only; clips are loaded one at a time.

    .venv\Scripts\python -I scripts\analysis\hfad_rep_identity_face_body.py [--fdmse-per-signer 25] [--seed 0]

Signals
  1. Face shape. Per clip: frames where the face is near-frontal and no hand is over the face; a stable subset of
     the 468 face-mesh points (eye corners, nose, face outline; mouth, lips, eyelids and brows left out because they
     move with expression); every frame shape-normalised (centre, unit size, best rotation = Procrustes); clip mean.
     Variants: 2D (x, y in pixels, near-frontal frames only) and 3D (x, y, z in pixels, head rotation removed
     rigidly, any frame with yaw proxy < 0.25); each on the "full" subset (52 points) and on an "upper" subset
     (39 points, no lower jaw, so mouth opening cannot move it) and an "inner" subset (16 points: eye corners +
     nose only, no face outline). Clip means are put in one frame by generalised
     Procrustes; the distance between two clip means is the Euclidean distance between them x 100
     (= Procrustes distance in % of face size).
     Calibration: same person / different clips (within person205, HFAD, Hassan (also across his 11 YouTube
     videos), PSL dictionary signers (M3 visual signer clusters), Spreadthesign man / woman, FDMSE 20 signers) and
     different people (dictionary clusters, ST man vs woman, FDMSE signers, WLPSL: the 8 men of one word;
     plus across datasets).
  2. Body: shoulder width, upper arm, forearm, hand length, face size ratios, head height, head roll, rest posture,
     dominant hand. Between-person spread from FDMSE / dictionary / WLPSL. Extraction check: our HFAD (legacy
     Holistic) against the dataset maintainer's own CSV landmarks of the SAME 100 HFAD videos.

Outputs (summary numbers only; no meshes): results/analysis_hfad_rep/identity/face_identity.json,
face_pairs_summary.csv, face_person_level.csv, body_summary.csv, body_identity.json
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LM = ROOT / "data" / "landmarks"
OUT = ROOT / "results" / "analysis_hfad_rep" / "identity"
F0 = 75  # face slice start in our (T, 543, 3) layout

EYE = [33, 133, 362, 263]
NOSE = [1, 4, 5, 6, 168, 197, 195, 2, 98, 327, 64, 294]
OVAL_UP = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
           288, 58]
OVAL_LOW = [397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172]
SUBSETS = {"full": EYE + NOSE + OVAL_UP + OVAL_LOW, "upper": EYE + NOSE + OVAL_UP,
           "inner": EYE + NOSE}   # inner: no face outline at all (the outline is the most model-dependent part)
VARIANTS = [(s, d) for s in SUBSETS for d in (2, 3)]
HAND_PROBE = [15, 16, 17, 18, 19, 20, 21, 22]  # pose wrists, pinkies, index, thumbs (always present)


# ------------------------------------------------------------------------------------------------ geometry

def normalise(X):
    """(..., K, D) -> centred, unit Frobenius size."""
    X = X - X.mean(-2, keepdims=True)
    return X / np.linalg.norm(X, axis=(-2, -1), keepdims=True)


def align_to(X, ref):
    """Rotate X (..., K, D) onto ref (K, D) (both normalised); no reflection."""
    H = np.einsum("...kd,ke->...de", X, ref)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.ones(U.shape[:-1])
    D[..., -1] = d
    R = (U * D[..., None, :]) @ Vt
    return X @ R


def face_frames(lm, w, h):
    """Per frame: face points in pixels (T, 468, 3), validity masks for the 2D and 3D variants, yaw proxy."""
    f = lm[:, F0:F0 + 468, :3].astype(np.float64)
    px = np.stack([f[..., 0] * w, f[..., 1] * h, f[..., 2] * w], -1)
    ok = np.isfinite(px[:, SUBSETS["full"]]).all(axis=(1, 2))
    yaw = (px[:, 1, 0] - (px[:, 234, 0] + px[:, 454, 0]) / 2) / np.abs(px[:, 454, 0] - px[:, 234, 0])
    # hand over the face: any pose hand point or hand landmark inside the face box (+10%)
    lo, hi = np.nanmin(px[..., :2], axis=1), np.nanmax(px[..., :2], axis=1)
    pad = 0.10 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    hp = np.concatenate([lm[:, HAND_PROBE, :2], lm[:, 33:75, :2]], 1).astype(np.float64)
    hp = np.stack([hp[..., 0] * w, hp[..., 1] * h], -1)
    inside = ((hp >= lo[:, None]) & (hp <= hi[:, None])).all(-1)
    occl = np.where(np.isfinite(hp).all(-1), inside, False).any(1)
    ok &= ~occl
    m2 = ok & (np.abs(yaw) < 0.06)
    m3 = ok & (np.abs(yaw) < 0.25)
    return px, m2, m3, occl


class FaceAcc:
    def __init__(self):
        self.ref = {}
        self.rows = []      # (meta dict, {variant: clip-mean (K, D)}, n frames per variant)

    def add(self, meta, lm, w, h, min_frames=3):
        px, m2, m3, occl = face_frames(lm, w, h)
        means, nfr, spread = {}, {}, {}
        for s, d in VARIANTS:
            m = m2 if d == 2 else m3
            if m.sum() < min_frames:
                continue
            X = normalise(px[m][:, SUBSETS[s], :d])
            key = f"{s}{d}d"
            if key not in self.ref:
                self.ref[key] = X[0]
            A = align_to(X, self.ref[key])
            mu = normalise(A.mean(0))
            means[key] = mu
            nfr[key] = int(m.sum())
            spread[key] = float(np.linalg.norm(align_to(A, mu) - mu, axis=(-2, -1)).mean() * 100)
        self.rows.append({**meta, "means": means, "nfr": nfr, "spread": spread,
                          "occluded_share": float(occl.mean()), "frames": int(len(lm))})


def gpa(mats, iters=4):
    ref = normalise(mats.mean(0))
    for _ in range(iters):
        mats = align_to(mats, ref)
        ref = normalise(mats.mean(0))
    return mats, ref


# ------------------------------------------------------------------------------------------------ body

def body_stats(lm, w, h):
    p = lm[:, :75, :2].astype(np.float64) * np.array([w, h])
    f = lm[:, F0:F0 + 468, :2].astype(np.float64) * np.array([w, h]) if lm.shape[1] > 75 else None
    nrm = lambda a, b: np.linalg.norm(p[:, a] - p[:, b], axis=-1)  # noqa: E731
    q90 = lambda v: float(np.nanpercentile(v, 90)) if np.isfinite(v).sum() >= 3 else np.nan  # noqa: E731
    med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).sum() >= 1 else np.nan  # noqa: E731
    sw = med(nrm(11, 12))
    mid = (p[:, 11] + p[:, 12]) / 2
    r = {"sw_px": sw,
         "upper_arm_L": q90(nrm(11, 13)) / sw, "upper_arm_R": q90(nrm(12, 14)) / sw,
         "forearm_L": q90(nrm(13, 15)) / sw, "forearm_R": q90(nrm(14, 16)) / sw,
         "hand_L": q90(nrm(33, 33 + 9)) / sw, "hand_R": q90(nrm(54, 54 + 9)) / sw,
         "head_up": med(mid[:, 1] - p[:, 0, 1]) / sw,
         "shoulder_tilt_deg": med(np.degrees(np.arctan2(p[:, 11, 1] - p[:, 12, 1], p[:, 11, 0] - p[:, 12, 0]))),
         "eye_pose_dist": med(nrm(2, 5)) / sw}
    if f is not None and np.isfinite(f[:, [33, 263, 234, 454, 10, 152]]).any():
        fw = med(np.linalg.norm(f[:, 454] - f[:, 234], axis=-1))
        fh = med(np.linalg.norm(f[:, 152] - f[:, 10], axis=-1))
        io = med(np.linalg.norm(f[:, 263] - f[:, 33], axis=-1))
        r.update(face_w=fw / sw, face_h=fh / sw, interocular=io / sw, face_h_over_w=fh / fw,
                 hand_over_face_h=np.nanmean([q90(nrm(33, 42)), q90(nrm(54, 63))]) / fh,
                 head_roll_deg=med(np.degrees(np.arctan2(f[:, 263, 1] - f[:, 33, 1], f[:, 263, 0] - f[:, 33, 0]))))
    # rest posture: wrists in the first and last 3 frames, relative to the shoulder mid point, in sw (y down)
    for tag, sl in (("start", slice(0, 3)), ("end", slice(-3, None))):
        for side, i in (("L", 15), ("R", 16)):
            v = (p[sl, i] - mid[sl]) / sw
            r[f"rest_{tag}_{side}_x"], r[f"rest_{tag}_{side}_y"] = med(v[:, 0]), med(v[:, 1])
    lw, rw = p[:, 15] / sw, p[:, 16] / sw
    lt, rt = np.nansum(np.linalg.norm(np.diff(lw, axis=0), axis=1)), np.nansum(np.linalg.norm(np.diff(rw, axis=0), axis=1))
    r["left_travel_share"] = float(lt / (lt + rt + 1e-9))
    return r


BODY_KEYS = ["upper_arm_L", "upper_arm_R", "forearm_L", "forearm_R", "hand_L", "hand_R", "head_up", "face_w",
             "face_h", "interocular", "face_h_over_w", "hand_over_face_h", "eye_pose_dist", "head_roll_deg",
             "shoulder_tilt_deg", "rest_start_R_y", "rest_start_L_y", "rest_end_R_y", "rest_end_L_y",
             "left_travel_share"]


# ------------------------------------------------------------------------------------------------ sources

def load(path):
    with np.load(path, allow_pickle=False) as z:
        lm = z["lm"].astype(np.float32)
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return lm, meta


def sources(fdmse_per_signer, seed):
    rng = np.random.default_rng(seed)
    pairs = list(csv.DictReader(open(ROOT / "configs/test_pairs_100.csv", encoding="utf-8")))
    gl = {r["hfad_gloss"]: r["word_id"] for r in pairs if r["hfad_gloss"]}
    for p in sorted((LM / "hfad_rep/person205_front").glob("*.npz")):
        g = p.stem.split("_", 1)[1]
        yield {"dataset": "person205", "person": "person205", "session": "", "clip": p.stem,
               "word": gl.get(g, "")}, p
    for p in sorted((LM / "hfad").glob("*.npz")):
        yield {"dataset": "hfad", "person": "hfad", "session": "", "clip": p.stem,
               "word": gl.get(p.stem.split("_", 1)[1], "")}, p
    sig = {r["word_id"]: r for r in csv.DictReader(open(ROOT / "results/analysis_m3/psl_signer_visual.csv",
                                                         encoding="utf-8"))}
    for p in sorted((LM / "psl_dictionary").glob("*/*.npz")):
        wid = p.stem.split("-", 1)[0]
        s = sig.get(wid)
        if s:
            yield {"dataset": "dictionary", "person": "dict:" + s["signer_cluster"], "session": "",
                   "clip": p.stem, "word": wid, "certain": s["certain"]}, p
    for p in sorted((LM / "hassan").glob("*.npz")):
        yield {"dataset": "hassan", "person": "hassan", "session": p.stem.rsplit("_", 1)[0], "clip": p.stem,
               "word": ""}, p
    for r in csv.DictReader(open(ROOT / "configs/spreadthesign_select.csv", encoding="utf-8")):
        p = LM / r["npz_path"]
        if r["signer"] and p.exists():
            yield {"dataset": "spreadthesign", "person": "st:" + r["signer"], "session": "", "clip": p.stem,
                   "word": r["word_id"]}, p
    for p in sorted((LM / "wlpsl").glob("*/*.npz")):
        yield {"dataset": "wlpsl", "person": f"wlpsl:{p.parent.name}#{p.stem}", "session": p.parent.name,
               "clip": f"{p.parent.name}/{p.stem}", "word": p.parent.name}, p
    for sd in sorted((LM / "fdmse_front").glob("s00*")):
        fs = sorted(sd.glob("*.npz"))
        for k in sorted(rng.choice(len(fs), size=min(fdmse_per_signer, len(fs)), replace=False)):
            yield {"dataset": "fdmse", "person": "fdmse:" + sd.name, "session": "", "clip": fs[k].stem,
                   "word": ""}, fs[k]


# ------------------------------------------------------------------------------------------------ pairs

def pair_kind(a, b):
    da, db = a["dataset"], b["dataset"]
    if {da, db} == {"person205", "hfad"}:
        return "TARGET person205 vs HFAD"
    if da == db == "person205":
        return "same person: person205"
    if "person205" in (da, db):
        other = db if da == "person205" else da
        return f"person205 vs {other} (different person, Tasks vs legacy)"
    if da == db == "wlpsl":
        return "diff person, same dataset: wlpsl same word" if a["session"] == b["session"] else None
    if da == db:
        if a["person"] == b["person"]:
            if da == "hassan":
                return ("same person: hassan same video" if a["session"] == b["session"]
                        else "same person: hassan other video")
            return f"same person: {da}"
        return f"diff person, same dataset: {da}"
    return "diff person, cross dataset (legacy)" if "hfad" not in (da, db) else "diff person, cross dataset: hfad vs other legacy"


def q(v, ps=(5, 25, 50, 75, 95)):
    v = np.asarray(v, float)
    return {f"p{p}": round(float(np.percentile(v, p)), 3) for p in ps} | {"n": int(len(v))} if len(v) else {"n": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fdmse-per-signer", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    acc = FaceAcc()
    body = []
    for k, (meta, path) in enumerate(sources(a.fdmse_per_signer, a.seed)):
        lm, m = load(path)
        w, h = int(m.get("width") or 640), int(m.get("height") or 480)
        acc.add({**meta, "w": w, "h": h}, lm, w, h)
        body.append({**meta, **body_stats(lm, w, h)})
        if k % 200 == 0:
            print(k, meta["dataset"], flush=True)
    rows = acc.rows
    print("clips", len(rows), flush=True)

    res = {"variants": {}, "coverage": {}}
    by_ds = defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)
    for ds_, rs in by_ds.items():
        res["coverage"][ds_] = {"clips": len(rs), "resolution": f"{rs[0]['w']}x{rs[0]['h']}",
                                **{f"clips_with_{v}": sum(v in r["means"] for r in rs) for v in ("full2d", "full3d")},
                                "median_frames_used_2d": float(np.median([r["nfr"].get("full2d", 0) for r in rs])),
                                "median_frames_used_3d": float(np.median([r["nfr"].get("full3d", 0) for r in rs])),
                                "median_hand_over_face_share": round(float(np.median([r["occluded_share"] for r in rs])), 3),
                                "median_within_clip_spread_full2d": round(float(np.nanmedian(
                                    [r["spread"].get("full2d", np.nan) for r in rs])), 3)}
    summary_rows, person_rows = [], []
    for s, d in VARIANTS:
        key = f"{s}{d}d"
        idx = [i for i, r in enumerate(rows) if key in r["means"]]
        M, _ = gpa(np.stack([rows[i]["means"][key] for i in idx]))
        V = M.reshape(len(idx), -1)
        sq = (V ** 2).sum(1)
        Dm = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * V @ V.T, 0)) * 100
        kinds = defaultdict(list)
        meta = [rows[i] for i in idx]
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                kd = pair_kind(meta[i], meta[j])
                if kd:
                    kinds[kd].append(Dm[i, j])
        vres = {kd: q(v) for kd, v in sorted(kinds.items())}
        # same-word pairs person205 vs HFAD (the same sign being made, so mouth / expression most comparable)
        pw = [Dm[i, j] for i in range(len(idx)) for j in range(len(idx))
              if meta[i]["dataset"] == "person205" and meta[j]["dataset"] == "hfad" and meta[i]["word"]
              and meta[i]["word"] == meta[j]["word"]]
        vres["TARGET person205 vs HFAD, same word only"] = q(pw)
        # AUC-style: share of different-person pairs (same dataset) that are closer than the median target pair
        diff_same_ds = np.concatenate([v for kd, v in kinds.items() if kd.startswith("diff person, same dataset")])
        same_all = np.concatenate([v for kd, v in kinds.items() if kd.startswith("same person")])
        tgt = np.median(kinds["TARGET person205 vs HFAD"])
        vres["target_median_percentile_in_same_person_pairs"] = round(float((same_all < tgt).mean() * 100), 1)
        vres["target_median_percentile_in_diff_person_same_dataset_pairs"] = round(float((diff_same_ds < tgt).mean() * 100), 1)
        # person level: means of a person's clip means; split-half floor for persons with >= 10 clips
        persons = defaultdict(list)
        for i, r in enumerate(meta):
            if r["dataset"] != "wlpsl":
                persons[r["person"]].append(i)
        persons = {p: ix for p, ix in persons.items() if len(ix) >= 5}
        mean = {p: normalise(M[ix].mean(0)) for p, ix in persons.items()}
        refm = normalise(np.mean(list(mean.values()), 0))
        mean = {p: align_to(v, refm) for p, v in mean.items()}
        rng = np.random.default_rng(0)
        split = {}
        for p, ix in persons.items():
            if len(ix) >= 10:
                ds_ = []
                for _ in range(20):
                    pr = rng.permutation(ix)
                    h1, h2 = normalise(M[pr[: len(pr) // 2]].mean(0)), normalise(M[pr[len(pr) // 2:]].mean(0))
                    ds_.append(np.linalg.norm(align_to(h2, h1) - h1) * 100)
                split[p] = float(np.mean(ds_))
        pd = lambda x, y: float(np.linalg.norm(align_to(mean[y], mean[x]) - mean[x]) * 100)  # noqa: E731
        plist = sorted(mean)
        between = {(x, y): pd(x, y) for ii, x in enumerate(plist) for y in plist[ii + 1:]}
        legacy_between = [v for (x, y), v in between.items() if "person205" not in (x, y)]
        legacy_between_same_ds = [v for (x, y), v in between.items() if "person205" not in (x, y)
                                  and x.split(":")[0] == y.split(":")[0] and ":" in x]
        near205 = sorted(((pd("person205", y), y) for y in plist if y != "person205"))
        nearH = sorted(((pd("hfad", y), y) for y in plist if y != "hfad"))
        # outlierness: distance of each person mean to the legacy grand mean
        leg = normalise(np.mean([mean[p] for p in plist if p != "person205"], 0))
        to_grand = {p: float(np.linalg.norm(align_to(mean[p], leg) - leg) * 100) for p in plist}
        vres["person_level"] = {
            "n_persons": len(plist), "clips_per_person": {p: len(persons[p]) for p in plist},
            "split_half_same_person": {p: round(v, 3) for p, v in split.items()},
            "person205_vs_hfad": round(pd("person205", "hfad"), 3),
            "legacy_between_person_all": q(legacy_between), "legacy_between_person_same_dataset": q(legacy_between_same_ds),
            "person205_nearest": [(y, round(v, 3)) for v, y in near205[:6]],
            "hfad_nearest": [(y, round(v, 3)) for v, y in nearH[:6]],
            "hfad_rank_among_person205_neighbours": 1 + [y for _, y in near205].index("hfad"),
            "person205_rank_among_hfad_neighbours": 1 + [y for _, y in nearH].index("person205"),
            "distance_to_legacy_grand_mean": {"person205": round(to_grand["person205"], 3), "hfad": round(to_grand["hfad"], 3),
                                              "legacy_persons": q([v for p, v in to_grand.items() if p != "person205"]),
                                              "person205_rank_of_all": 1 + sorted(to_grand.values(), reverse=True).index(to_grand["person205"])}}
        # ---- candidate identity test: person205 vs every non-WLPSL person (HFAD, Hassan, each dictionary signer, ...)
        # statistic = median clip-pair distance between two persons. Calibration on known identities:
        # same person = within-person clip pairs (persons with >= 5 clips; Hassan also across his YouTube videos);
        # different people = pairs of persons inside one dataset (dictionary clusters, ST man / woman, FDMSE).
        lab_ = np.array([r["person"] for r in meta])
        dsl = np.array([r["dataset"] for r in meta])
        allp = sorted({p for p, d_ in zip(lab_, dsl) if d_ != "wlpsl"})
        ix_ = {p: np.where(lab_ == p)[0] for p in allp}
        i205 = ix_["person205"]
        med205 = {p: float(np.median(Dm[np.ix_(i205, ix_[p])])) for p in allp if p != "person205"}
        same_known = {}
        for p in allp:
            ix = ix_[p]
            if len(ix) >= 5:
                sub = Dm[np.ix_(ix, ix)][np.triu_indices(len(ix), 1)]
                same_known[p] = float(np.median(sub))
        hz = ix_["hassan"]
        sess = np.array([meta[i]["session"] for i in hz])
        cross = Dm[np.ix_(hz, hz)][sess[:, None] != sess[None]]
        same_known["hassan (across videos)"] = float(np.median(cross))
        diff_known = {}
        for ii_, p in enumerate(allp):
            for p2 in allp[ii_ + 1:]:
                d1, d2 = meta[ix_[p][0]]["dataset"], meta[ix_[p2][0]]["dataset"]
                if d1 == d2 and d1 in ("dictionary", "spreadthesign", "fdmse") and len(ix_[p]) >= 3 and len(ix_[p2]) >= 3:
                    diff_known[f"{p} | {p2}"] = float(np.median(Dm[np.ix_(ix_[p], ix_[p2])]))
        order = sorted(med205, key=med205.get)
        vres["candidates"] = {
            "same_person_known_medians": {k: round(v, 3) for k, v in same_known.items()},
            "same_person_max": round(max(same_known.values()), 3),
            "diff_person_known_pair_medians": q(list(diff_known.values())),
            "diff_person_known_pair_min": round(min(diff_known.values()), 3),
            "n_known_diff_pairs": len(diff_known),
            "person205_to": {p: {"clips": int(len(ix_[p])), "median": round(med205[p], 3), "rank": 1 + order.index(p)}
                             for p in order}}
        res["variants"][key] = vres
        for kd, st in vres.items():
            if isinstance(st, dict) and "n" in st:
                summary_rows.append({"variant": key, "pair_kind": kd, **st})
        for p in plist:
            person_rows.append({"variant": key, "person": p, "clips": len(persons[p]),
                                "split_half": round(split.get(p, np.nan), 3),
                                "dist_to_person205": round(pd("person205", p), 3) if p != "person205" else "",
                                "dist_to_hfad": round(pd("hfad", p), 3) if p != "hfad" else "",
                                "dist_to_legacy_grand_mean": round(to_grand[p], 3)})
        print(key, "target median", round(tgt, 3), "person-level", round(pd("person205", "hfad"), 3), flush=True)
    (OUT / "face_identity.json").write_text(json.dumps(res, indent=1))
    with open(OUT / "face_pairs_summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["variant", "pair_kind", "n", "p5", "p25", "p50", "p75", "p95"])
        wr.writeheader()
        wr.writerows(summary_rows)
    with open(OUT / "face_person_level.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(person_rows[0]))
        wr.writeheader()
        wr.writerows(person_rows)

    # ------------------------------------------------------------------ body
    persons = defaultdict(list)
    for r in body:
        if r["dataset"] != "wlpsl":
            persons[r["person"]].append(r)
    prow = []
    for p, rs in sorted(persons.items()):
        if len(rs) < 5:
            continue
        prow.append({"person": p, "dataset": rs[0]["dataset"], "clips": len(rs),
                     **{k: round(float(np.nanmedian([r.get(k, np.nan) for r in rs])), 3) for k in BODY_KEYS}})
    wl = [r for r in body if r["dataset"] == "wlpsl"]
    prow.append({"person": "wlpsl (all 248 clips, 8 men per word, ids unknown)", "dataset": "wlpsl", "clips": len(wl),
                 **{k: round(float(np.nanmedian([r.get(k, np.nan) for r in wl])), 3) for k in BODY_KEYS}})
    with open(OUT / "body_summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(prow[0]))
        wr.writeheader()
        wr.writerows(prow)
    # between-person spread among legacy persons (person medians; persons with >= 5 clips; FDMSE + dictionary)
    leg = [r for r in prow if r["dataset"] in ("fdmse", "dictionary")]
    P = {r["person"]: r for r in prow}
    bres = {}
    for k in BODY_KEYS:
        vals = np.array([r[k] for r in leg], float)
        sd = float(np.nanstd(vals, ddof=1))
        diff = P["person205"][k] - P["hfad"][k]
        # the same statistic for every pair of legacy persons (how unusual is a difference this small/large?)
        pairdiff = np.abs(vals[:, None] - vals[None])[np.triu_indices(len(vals), 1)]
        bres[k] = {"person205": P["person205"][k], "hfad": P["hfad"][k], "diff": round(diff, 3),
                   "legacy_between_person_sd": round(sd, 3), "diff_in_sd": round(diff / sd, 2) if sd > 0 else None,
                   "share_of_legacy_person_pairs_with_smaller_abs_diff": round(float((pairdiff < abs(diff)).mean()), 3)}
    # dominant hand on the 100 words: same word, both signers
    w205 = {r["word"]: r["left_travel_share"] for r in body if r["dataset"] == "person205" and r["word"]}
    wh = {r["word"]: r["left_travel_share"] for r in body if r["dataset"] == "hfad" and r["word"]}
    common = sorted(set(w205) & set(wh))
    bres["dominant_hand_100_words"] = {
        "n_words": len(common),
        "person205_left_dominant": int(sum(w205[w] > 0.5 for w in common)),
        "hfad_left_dominant": int(sum(wh[w] > 0.5 for w in common)),
        "agree": int(sum((w205[w] > 0.5) == (wh[w] > 0.5) for w in common)),
        "corr_left_travel_share": round(float(np.corrcoef([w205[w] for w in common], [wh[w] for w in common])[0, 1]), 3),
        "person205_left_dominant_all_788": int(sum(r["left_travel_share"] > 0.5 for r in body if r["dataset"] == "person205"))}
    bres["extraction_check_hfad_legacy_vs_maintainer_csv"] = extraction_check()
    (OUT / "body_identity.json").write_text(json.dumps(bres, indent=1))
    print(json.dumps(bres, indent=1)[:3000])


def extraction_check():
    """Our legacy-Holistic HFAD npz vs the maintainer's CSV landmarks of the same 100 HFAD videos (pose + hands, no
    face; extractor configuration not documented): body-ratio differences that come from extraction alone."""
    pairs = list(csv.DictReader(open(ROOT / "configs/test_pairs_100.csv", encoding="utf-8")))
    keys = ["upper_arm_L", "upper_arm_R", "forearm_L", "forearm_R", "hand_L", "hand_R", "head_up", "eye_pose_dist",
            "shoulder_tilt_deg", "rest_start_R_y", "rest_end_R_y"]
    d = defaultdict(list)
    same_frames, hand_miss_agree, pose_px = 0, [], []
    for r in pairs:
        g = r["hfad_gloss"]
        c = ROOT / "data/raw/hfad_ref_landmarks_csv" / f"pk-hfad-1_{g}.landmarks-mediapipe-image.csv"
        n = LM / "hfad" / f"pk-hfad-1_{g}.npz"
        if not (c.exists() and n.exists()):
            continue
        a = np.loadtxt(c, delimiter=",", skiprows=1, ndmin=2).reshape(-1, 75, 5)[..., :3].astype(np.float32)
        for sl in (slice(33, 54), slice(54, 75)):
            miss = (a[:, sl, :2] == 0).all(axis=(1, 2))
            a[miss, sl] = np.nan
        lm, _ = load(n)
        same_frames += int(len(a) == len(lm))
        if len(a) == len(lm):
            hand_miss_agree.append(float((np.isnan(a[:, 33:75, 0]).all(1) == np.isnan(lm[:, 33:75, 0]).all(1)).mean()))
            pose_px.append(float(np.nanmedian(np.linalg.norm((a[:, :33, :2] - lm[:, :33, :2]) * [640, 480], axis=-1))))
        s1, s2 = body_stats(lm[:, :75], 640, 480), body_stats(a, 640, 480)
        for k in keys:
            d[k].append(s1[k] - s2[k])
    return {"n_videos": len(d["head_up"]), "same_frame_count": same_frames,
            "hand_missing_frames_agree_share_median": round(float(np.median(hand_miss_agree)), 3),
            "pose_point_offset_px_median": round(float(np.median(pose_px)), 2),
            "legacy_minus_csv_median": {k: round(float(np.nanmedian(v)), 3) for k, v in d.items()},
            "legacy_minus_csv_abs_p90": {k: round(float(np.nanpercentile(np.abs(v), 90)), 3) for k, v in d.items()}}


if __name__ == "__main__":
    main()
