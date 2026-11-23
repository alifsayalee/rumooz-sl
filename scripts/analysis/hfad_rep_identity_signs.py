r"""Q-B: does person205 sign each of our 100 words the same way as the existing HFAD clip of that word?
Descriptive geometry only (no model, no recognition, no template matcher). numpy only (no torch): the model's input
frame (OpenHands 27 points, CenterAndScaleNormalize: origin between the shoulders, 1 unit = 1 shoulder width) is
rebuilt in numpy and checked against the torch-built numbers saved by signer_variation.py.

    .venv\Scripts\python -I scripts\analysis\hfad_rep_identity_signs.py

Measure = signer_variation.py's: dominant hand -> right block (mirror if the left wrist travels further), 5-frame
smoothing at 25 fps, dominant-hand wrist path over the frames with that hand, resampled to 32 steps, DTW cost per
step in shoulder widths ("path"); also handshape ("shape"), path with location removed ("path_c").

Pairs: person205 vs HFAD same word (100); person205 word w vs HFAD word v != w (9,900: the different-word baseline);
the same for person205 / HFAD vs the PSL dictionary takes; dictionary take 1 vs take 2 (same person twice);
extraction-only controls: our HFAD (legacy Holistic) vs the maintainer's CSV landmarks of the same HFAD video;
person205 vs itself decimated to 15 fps; person205 vs itself with HFAD's missing-hand frames removed.

Outputs: results/analysis_hfad_rep/identity/signs_per_word.csv, signs_summary.json;
contact sheets data/qc/hfad_rep/identity/sheet_most_different_<k>.png (15 most different words).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import signer_variation as sv  # noqa: E402  (imports rumooz_ml.dataset only; no torch at import time)
from rumooz_ml import dataset as ds  # noqa: E402

LM = ROOT / "data" / "landmarks"
OUT = ROOT / "results" / "analysis_hfad_rep" / "identity"
QC = ROOT / "data" / "qc" / "hfad_rep" / "identity"
OH27 = [0, 2, 5, 11, 12, 13, 14, 33, 37, 38, 41, 42, 45, 46, 49, 50, 53, 54,
        58, 59, 62, 63, 66, 67, 70, 71, 74]   # rumooz_ml.openhands_compat.OPENHANDS_27
KEYS = ("path", "path_c", "shape")


def prep(lm, fps, w, h, t_ms=None, start=None, end=None):
    """numpy twin of ds.prepare_clip with signer_variation's LOADER (25 fps, no gap fill, 16:9 canvas) followed by
    sv.model_frame: (T', 27, 2), missing points NaN."""
    xy = ds.to_canvas(np.array(lm[:, :75, :2], dtype=np.float32), w, h, 16 / 9)
    s = 0 if start is None else int(start)
    e = len(xy) - 1 if end is None else int(end)
    xy = xy[s:e + 1]
    times = (np.asarray(t_ms, float)[s:e + 1] / 1000.0 if t_ms is not None and len(t_ms) == len(lm)
             else np.arange(s, e + 1) / float(fps))
    xy = ds.resample_time(xy, times, 25.0)[:, OH27]
    z = np.nan_to_num(xy, nan=0.0)
    c = ((z[:, 3] + z[:, 4]) / 2).mean(0)
    sc = 1.0 / np.linalg.norm(z[:, 3] - z[:, 4], axis=-1).mean()
    bottom = float((ds.to_canvas(np.array([[0.5, 1.0]], np.float32), w, h, 16 / 9)[0, 1] - c[1]) * sc)
    return ((xy - c) * sc).astype(np.float32), bottom


def clip_record(ab):
    a, bottom = ab
    a, mir = sv.canonical(a)
    sm = sv.smooth(a)
    return {"a": a, "mirrored": mir, "f": sv.features(sm), "st": sv.streams(sm), "bottom": bottom}


def load_npz_rec(path, start=None, end=None, decimate=1):
    d = ds.load_npz(path)
    w, h, fps = ds.geometry(d["meta"], "hfad")
    lm, t = d["lm"], d["t_ms"]
    if decimate > 1:
        lm = lm[::decimate]
        t = t[::decimate] if t is not None else None
        fps = fps / decimate
    return clip_record(prep(lm, fps, w, h, t, start, end))


def load_csv_rec(path):
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2).reshape(-1, 75, 5)[..., :3].astype(np.float32)
    for sl in (slice(33, 54), slice(54, 75)):
        a[(a[:, sl, :2] == 0).all(axis=(1, 2)), sl] = np.nan
    return clip_record(prep(a, 25.0, 640, 480))


def dtw_pairs(A, B, key, batch=1500):
    out = []
    for s in range(0, len(A), batch):
        out.append(sv.dtw_batch(np.stack([x[key] for x in A[s:s + batch]]), np.stack([x[key] for x in B[s:s + batch]])))
    return np.concatenate(out) if out else np.array([])


def q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return ({f"p{p}": round(float(np.percentile(v, p)), 3) for p in (5, 25, 50, 75, 95)} | {"n": int(len(v))}
            if len(v) else {"n": 0})


def add_matched(rec, thr):
    """Framing match: HFAD's 640x480 frame ends about 1.6-2.2 shoulder widths below the shoulders, so its hands are
    lost whenever they drop to rest; person205's upright frame shows them at rest. Hand points of frames whose wrist
    is lower than `thr` are set to missing, in every clip of every source alike (HFAD itself is barely affected)."""
    b = rec["a"].copy()
    for blk in (sv.RH, sv.LH):
        low = b[:, blk[0], 1] > thr
        b[np.ix_(low, blk)] = np.nan
    sm = sv.smooth(b)
    rec["stm"], rec["fm"] = sv.streams(sm), sv.features(sm)


def analyse(K, FK, words, P, H, C, Dt, P15, PM, D_unused, pairs, review, clean, full):
    """All pair statistics with stream key K ('st' = raw, 'stm' = framing-matched)."""
    ok = [w for w in words if P[w][K] is not None and H[w][K] is not None]
    # ---------------------------------------------------------------- same word and different word pairs
    same = {k: dtw_pairs([P[w][K] for w in ok], [H[w][K] for w in ok], k) for k in KEYS}
    ii, jj = [(a, b) for a in ok for b in ok if a != b], None
    diff = {k: dtw_pairs([P[a][K] for a, b in ii], [H[b][K] for a, b in ii], k) for k in ("path", "shape")}
    D = {k: defaultdict(list) for k in diff}
    for n, (a, b) in enumerate(ii):
        for k in diff:
            D[k][a].append(diff[k][n])
            D[k][b].append(diff[k][n])
    res = {"n_words": len(words), "n_words_scored": len(ok)}
    res["person205_vs_hfad_same_word"] = {k: q(v) for k, v in same.items()}
    res["person205_vs_hfad_different_word"] = {k: q(v) for k, v in diff.items()}

    # controls
    def pair_same(X, Y, ws, k):
        ws = [w for w in ws if w in X and w in Y and X[w][K] is not None and Y[w][K] is not None]
        return ws, dtw_pairs([X[w][K] for w in ws], [Y[w][K] for w in ws], k)
    cw, cpath = pair_same(H, C, ok, "path")
    _, cshape = pair_same(H, C, ok, "shape")
    res["control_extraction_hfad_legacy_vs_maintainer_csv"] = {"path": q(cpath), "shape": q(cshape),
                                                               "note": "same HFAD video, two extractions"}
    fw, fpath = pair_same(P, P15, ok, "path")
    res["control_fps_person205_30_vs_15fps"] = {"path": q(fpath)}
    mw, mpath = pair_same(P, PM, ok, "path")
    _, mshape = pair_same(P, PM, ok, "shape")
    res["control_missing_hands_person205_vs_itself_with_hfad_gaps"] = {"path": q(mpath), "shape": q(mshape)}
    T1 = {w: Dt[w][0] for w in Dt if len(Dt[w]) == 2}
    T2 = {w: Dt[w][1] for w in Dt if len(Dt[w]) == 2}
    tw, tpath = pair_same(T1, T2, ok, "path")
    _, tshape = pair_same(T1, T2, ok, "shape")
    res["dictionary_take1_vs_take2_same_person_twice"] = {"path": q(tpath), "shape": q(tshape)}
    # versus the dictionary (training) clips: mean over the 2 takes
    def vs_dict(X, k):
        out = {}
        for w in ok:
            vals = [float(sv.dtw_batch(X[w][K][k][None], t[K][k][None])[0]) for t in Dt.get(w, []) if t[K] is not None]
            out[w] = float(np.mean(vals)) if vals else np.nan
        return out
    p_dict = {k: vs_dict(P, k) for k in ("path", "shape")}
    h_dict = {k: vs_dict(H, k) for k in ("path", "shape")}
    res["person205_vs_dictionary_same_word"] = {k: q(list(v.values())) for k, v in p_dict.items()}
    res["hfad_vs_dictionary_same_word"] = {k: q(list(v.values())) for k, v in h_dict.items()}
    # dictionary different-word baseline for person205 (each word vs take 1 of 20 other words)
    rng = np.random.default_rng(0)
    dd = []
    for w in ok:
        others = [v for v in ok if v != w and v in T1 and T1[v][K] is not None]
        for v in rng.choice(others, size=min(20, len(others)), replace=False):
            dd.append(float(sv.dtw_batch(P[w][K]["path"][None], T1[v][K]["path"][None])[0]))
    res["person205_vs_dictionary_different_word"] = {"path": q(dd)}

    # ---------------------------------------------------------------- per word table and flags
    rows_out = []
    lab = {r["word_id"]: r for r in pairs}
    for n, w in enumerate(ok):
        dpath, dshape = same["path"][n], same["shape"][n]
        rank = float((np.asarray(D["path"][w]) < dpath).mean() * 100)
        srank = float((np.asarray(D["shape"][w]) < dshape).mean() * 100)
        base = float(np.median(D["path"][w]))
        fp, fh = P[w][FK], H[w][FK]
        flag = []
        if dpath > 0.40:
            flag.append("path>0.40")
        if rank > 10:
            flag.append("path_rank>10%")
        if srank > 10:
            flag.append("shape_rank>10%")
        rv = review.get(w, {})
        rows_out.append({
            "word_id": w, "label": lab[w]["english_label"], "hfad_gloss": lab[w]["hfad_gloss"],
            "path": round(dpath, 3), "path_c": round(same["path_c"][n], 3), "shape": round(dshape, 3),
            "diff_word_median_path": round(base, 3), "path_ratio_to_diff_word": round(dpath / base, 3),
            "path_rank_pct_among_diff_word": round(rank, 1), "shape_rank_pct_among_diff_word": round(srank, 1),
            "p205_vs_dict_path": round(p_dict["path"][w], 3), "hfad_vs_dict_path": round(h_dict["path"][w], 3),
            "hfad_legacy_vs_csv_path": round(float(cpath[cw.index(w)]), 3) if w in cw else "",
            "wrist_height_p205_minus_hfad_sw": round(fp["wrist_y_up"] - fh["wrist_y_up"], 3),
            "duration_p205_s": round(fp["dur_s"], 2), "duration_hfad_s": round(fh["dur_s"], 2),
            "hand_rate_p205": round(fp["hand_rate"], 2), "hand_rate_hfad": round(fh["hand_rate"], 2),
            "two_hand_p205": round(fp["two_hand"], 2), "two_hand_hfad": round(fh["two_hand"], 2),
            "mirrored_p205": int(P[w]["mirrored"]), "mirrored_hfad": int(H[w]["mirrored"]),
            "auto_flags": ";".join(flag), "review_verdict": rv.get("verdict", ""),
            "in_clean": int(w in clean), "in_full": int(w in full)})
    rows_out.sort(key=lambda r: -r["path"])
    sp = np.array([r["path"] for r in rows_out])
    res["bands_from_signer_variation_findings"] = {"same_person_twice": "0.10-0.17", "two_people_same_sign": "0.26-0.37",
                                                   "different_signs": "0.40-0.64"}
    res["share_same_word_path_le_0.20"] = round(float((sp <= 0.20).mean()), 3)
    res["share_same_word_path_0.20_0.40"] = round(float(((sp > 0.20) & (sp <= 0.40)).mean()), 3)
    res["share_same_word_path_gt_0.40"] = round(float((sp > 0.40).mean()), 3)
    res["auto_flagged_words"] = [r["word_id"] + ":" + r["label"] for r in rows_out if r["auto_flags"]]
    res["missing_or_unscored"] = sorted(set(lab) - set(ok))
    res["corr_duration_p205_hfad"] = round(float(np.corrcoef([r["duration_p205_s"] for r in rows_out],
                                                             [r["duration_hfad_s"] for r in rows_out])[0, 1]), 3)
    res["median_duration_ratio_p205_over_hfad"] = round(float(np.median([r["duration_p205_s"] / r["duration_hfad_s"] for r in rows_out])), 3)
    res["median_wrist_height_diff_p205_minus_hfad_sw"] = round(float(np.median([r["wrist_height_p205_minus_hfad_sw"] for r in rows_out])), 3)
    return res, rows_out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    pairs = list(csv.DictReader(open(ROOT / "configs/test_pairs_100.csv", encoding="utf-8")))
    review = {r["word_id"]: r for r in csv.DictReader(open(ROOT / "configs/same_sign_review_pass1.csv", encoding="utf-8"))}
    subsets = json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8"))
    clean, full = set(subsets["clean"]), set(subsets["full"])
    overrides = ds.read_split_overrides(ROOT / "configs/split_overrides.csv")

    words, P, H, C, Dt, P15, PM = [], {}, {}, {}, {}, {}, {}
    for r in pairs:
        w, g = r["word_id"], r["hfad_gloss"]
        p205 = LM / "hfad_rep/person205_front" / f"pk-hfad-1_{g}.npz"
        hf = LM / "hfad" / f"pk-hfad-1_{g}.npz"
        if not (p205.exists() and hf.exists()):
            continue
        words.append(w)
        P[w], H[w] = load_npz_rec(p205), load_npz_rec(hf)
        P15[w] = load_npz_rec(p205, decimate=2)
        c = ROOT / "data/raw/hfad_ref_landmarks_csv" / f"pk-hfad-1_{g}.landmarks-mediapipe-image.csv"
        if c.exists():
            C[w] = load_csv_rec(c)
        npz = ds.raw_to_npz(r["psl_path"], LM)
        if Path(npz).exists():
            segs, _, d = ds.dictionary_takes(Path(npz), override=overrides.get(Path(npz).stem))
            ww, hh, fps = ds.geometry(d["meta"], "psl_dictionary")
            Dt[w] = [clip_record(prep(d["lm"], fps, ww, hh, d["t_ms"], s, e)) for s, e in segs[:2]]
            del d
        # person205 with HFAD's missing-hand frames (time-normalised) removed
        hm = np.isnan(H[w]["a"]).any(-1)                               # (Th, 27)
        idx = np.round(np.linspace(0, len(hm) - 1, len(P[w]["a"]))).astype(int)
        b = P[w]["a"].copy()
        miss_r, miss_l = hm[idx][:, sv.RH].any(1), hm[idx][:, sv.LH].any(1)
        b[np.ix_(miss_r, sv.RH)] = np.nan
        b[np.ix_(miss_l, sv.LH)] = np.nan
        sm = sv.smooth(b)
        PM[w] = {"st": sv.streams(sm), "f": sv.features(sm), "a": b}
    print("words", len(words), "csv", len(C), "dict", len(Dt), flush=True)

    # ---------------------------------------------------------------- verification against the torch pipeline
    ver = {}
    cf = ROOT / "results/analysis_signer_variation/clips_features.csv"
    if cf.exists():
        rows = list(csv.DictReader(open(cf, encoding="utf-8")))
        ref = {r["sign"]: r for r in rows if r["source"] == "HFAD"}
        diffs = defaultdict(list)
        for w in words:
            if w in ref:
                for k in ("frames", "shoulder_w", "upper_arm", "forearm", "wrist_y_up", "path_per_s", "hand_rate"):
                    diffs[k].append(abs(float(ref[w][k]) - float(H[w]["f"][k])))
        ver["hfad_features_abs_diff_max"] = {k: round(float(np.nanmax(v)), 4) for k, v in diffs.items()}
        ver["hfad_clips_compared"] = len(diffs["frames"])
        # HFAD vs dictionary path distances from pairs_dtw.csv (torch-built) vs ours
        byid = {r["clip_id"]: r for r in rows}
        pd_ = list(csv.DictReader(open(ROOT / "results/analysis_signer_variation/pairs_dtw.csv", encoding="utf-8")))
        cmp_ = []
        for p in pd_:
            if not p["source"].startswith("ours"):
                continue
            ci, cj = byid[p["i"]], byid[p["j"]]
            src = {ci["source"], cj["source"]}
            if src != {"dictionary", "HFAD"} or ci["sign"] != cj["sign"] or ci["sign"] not in Dt:
                continue
            dct = ci if ci["source"] == "dictionary" else cj
            take = int(dct["rep"]) - 1
            if take < len(Dt[dct["sign"]]) and H[dct["sign"]]["st"] is not None and Dt[dct["sign"]][take]["st"] is not None:
                mine = float(sv.dtw_batch(H[dct["sign"]]["st"]["path"][None], Dt[dct["sign"]][take]["st"]["path"][None])[0])
                cmp_.append(abs(mine - float(p["path"])))
        ver["hfad_vs_dictionary_path_abs_diff"] = q(cmp_)
    print("verification", ver, flush=True)

    thr = float(np.percentile([H[w]["bottom"] for w in words], 5) - 0.1)
    for X in (P, H, C, P15, PM):
        for w in X:
            add_matched(X[w], thr)
    for w in Dt:
        for t in Dt[w]:
            add_matched(t, thr)
    res, rows_m = analyse("stm", "fm", words, P, H, C, Dt, P15, PM, None, pairs, review, clean, full)
    res_raw, rows_r = analyse("st", "f", words, P, H, C, Dt, P15, PM, None, pairs, review, clean, full)
    res = {"verification_numpy_vs_torch_pipeline": ver, "framing_threshold_sw_below_shoulders": round(thr, 3),
           "hfad_frame_bottom_sw": q([H[w]["bottom"] for w in words]),
           "person205_frame_bottom_sw": q([P[w]["bottom"] for w in words]),
           "MATCHED (primary)": res, "RAW (no framing match)": res_raw}
    raw = {r["word_id"]: r for r in rows_r}
    rows_out = []
    for r in rows_m:
        rr = raw[r["word_id"]]
        rows_out.append({**r, "path_raw": rr["path"], "shape_raw": rr["shape"],
                         "path_rank_pct_raw": rr["path_rank_pct_among_diff_word"]})
    with open(OUT / "signs_per_word.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        wr.writeheader()
        wr.writerows(rows_out)
    lab = {r["word_id"]: r for r in pairs}
    (OUT / "signs_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items()}, indent=1)[:6000], flush=True)

    # ---------------------------------------------------------------- contact sheets: 15 most different words
    top = rows_out[:15]
    for s in range(3):
        part = top[5 * s:5 * s + 5]
        sheet(part, lab, P, H, QC / f"sheet_most_different_{s + 1}.png")
    print("sheets in", QC, flush=True)


POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (0, 11), (0, 12)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]


def sheet(part, lab, P, H, out, n=7):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2 * len(part), n + 1, figsize=((n + 1) * 1.45, len(part) * 3.9))
    for i, r in enumerate(part):
        g = r["hfad_gloss"]
        for j, (path, tag) in enumerate(((LM / "hfad_rep/person205_front" / f"pk-hfad-1_{g}.npz", "person205"),
                                         (LM / "hfad" / f"pk-hfad-1_{g}.npz", "HFAD"))):
            d = ds.load_npz(path)
            lm, meta = d["lm"], d["meta"]
            p = lm[:, :75, :2] * np.array([meta["width"], meta["height"]], dtype=np.float32)
            idx = np.linspace(0, len(lm) - 1, n + 2).round().astype(int)[1:-1]
            sh = np.nanmedian(p[:, [11, 12]], axis=(0, 1))
            sw = np.nanmedian(np.linalg.norm(p[:, 11] - p[:, 12], axis=1))
            for k, t in enumerate(idx):
                ax = axes[2 * i + j, k]
                q_ = p[t]
                for a, b in POSE_EDGES:
                    ax.plot([q_[a, 0], q_[b, 0]], [q_[a, 1], q_[b, 1]], color="0.4", lw=1.0)
                for sl, col in ((slice(33, 54), "tab:orange"), (slice(54, 75), "tab:cyan")):
                    hnd = q_[sl]
                    if np.isfinite(hnd).all():
                        for a, b in HAND_EDGES:
                            ax.plot([hnd[a, 0], hnd[b, 0]], [hnd[a, 1], hnd[b, 1]], color=col, lw=0.9)
                ax.scatter(q_[[0, 11, 12, 13, 14, 15, 16], 0], q_[[0, 11, 12, 13, 14, 15, 16], 1], s=4, color="k")
                ax.set_xlim(sh[0] - 1.8 * sw, sh[0] + 1.8 * sw)
                ax.set_ylim(sh[1] + 2.4 * sw, sh[1] - 1.8 * sw)
                ax.set_aspect("equal")
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{100 * t // max(len(lm) - 1, 1)}%", fontsize=6)
                if k == 0:
                    ax.set_ylabel(f"{lab[r['word_id']]['english_label']}\n{tag}", fontsize=7)
        # trajectory panel (model frame, canonical dominant hand), both signers
        ax = axes[2 * i, n]
        for rec, col, tg in ((P[r["word_id"]], "tab:blue", "p205"), (H[r["word_id"]], "tab:red", "HFAD")):
            wr = sv.smooth(rec["a"])[:, sv.RH[0]]
            ax.plot(wr[:, 0], wr[:, 1], color=col, lw=1.2, label=tg + (" (m)" if rec["mirrored"] else ""))
            okk = np.isfinite(wr).all(1)
            if okk.any():
                ax.scatter(*wr[okk][0], color=col, s=10, marker="o")
        ax.scatter([-0.5, 0.5], [0, 0], color="k", s=8)
        ax.scatter([0], [np.nanmedian(H[r["word_id"]]["a"][:, 0, 1])], color="k", s=8, marker="^")
        ax.set_xlim(-2, 2); ax.set_ylim(1.5, -2.5); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(fontsize=5, loc="lower right")
        ax.set_title(f"path {r['path']:.2f} shape {r['shape']:.2f}", fontsize=6)
        axt = axes[2 * i + 1, n]
        axt.axis("off")
        axt.text(0, 0.9, f"rank {r['path_rank_pct_among_diff_word']:.0f}%\nvs dict: p205 {r['p205_vs_dict_path']:.2f}\n"
                 f"  HFAD {r['hfad_vs_dict_path']:.2f}\nreview: {r['review_verdict']}\n{r['auto_flags']}",
                 fontsize=6, va="top")
    fig.suptitle("top: person205, bottom: HFAD, same word. orange = signer's LEFT hand, cyan = RIGHT (MediaPipe "
                 "labels). Right column: dominant wrist path, shoulder widths (dots = shoulders, triangle = HFAD nose; "
                 "(m) = mirrored to right-dominant)", fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=105)
    plt.close(fig)


if __name__ == "__main__":
    main()
