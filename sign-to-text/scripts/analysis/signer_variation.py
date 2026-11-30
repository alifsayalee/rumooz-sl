r"""How differently do different people sign the SAME sign? Point-level comparison in the model's own coordinate frame
(OpenHands 27 points after CenterAndScaleNormalize: origin between the shoulders, 1 unit = 1 shoulder width), to see
which differences our augmentations already cover and which synthetic variation could add.

    .venv\Scripts\python -I scripts\analysis\signer_variation.py [--fdmse-words 300] [--out results/analysis_signer_variation]

Sources (all through rumooz_ml.dataset.prepare_clip with the training loader settings):
  PakSign   5 signers x 41 signs x ~5 repetitions (the 11 PakSign TEST words are left out); their own pose extraction
  WLPSL     31 adjectives x 8 different men (Bahria; phone, portrait); our MediaPipe extraction (data/landmarks/wlpsl)
  ours      the 100 words: dictionary take 1 + take 2 (same person twice), HFAD, Hassan (other people);
            dictionary signer labels from the M3 visual review (results/analysis_m3/psl_signer_visual.csv:
            16 people: 6 women, 8 men, 2 boys; each person signs different words)
  FDMSE     ISL, 20 signers x a random --fdmse-words words (studio); data/landmarks/fdmse_prep (model frame already)
Per clip: body proportions, where the hands are (signing space), how big and fast the movement is, duration,
two-handedness and handshape. Per pair of clips: DTW distance of the dominant-hand path and of its handshape,
for "same person twice", "two people, same sign" and "different signs" pairs, and how much of the between-person
distance is left after removing (a) where the hand is held and (b) how big the movement is.
Per-clip tables go to <out>/clips_*.csv (derived numbers, not for git); summary.md + summary.json + figures are the
report.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rumooz_ml import dataset as ds  # noqa: E402

LOADER = ds.LoaderConfig(target_fps=25.0, max_gap_s=0.0, canvas_aspect=16 / 9, missing_xy=(-3.78, -2.94))
MISS = (-3.78, -2.94)
FPS = 25.0
# indices into the 27 points (rumooz_ml.openhands_compat.OPENHANDS_27)
NOSE, LEYE, REYE, LSH, RSH, LEL, REL = range(7)
LH, RH = list(range(7, 17)), list(range(17, 27))   # wrist, thumb tip, index mcp/tip, middle mcp/tip, ring, pinky
MIRROR = [0, 2, 1, 4, 3, 6, 5, *RH, *LH]
N_RS = 32   # time steps after resampling (DTW input)


# ---------------------------------------------------------------------------------------------- loading

def model_frame(x) -> np.ndarray:
    """(2, T, 27) tensor/array -> (T, 27, 2) float array with missing points as NaN."""
    a = np.asarray(x, dtype=np.float32).transpose(1, 2, 0).copy()
    miss = (np.abs(a[..., 0] - MISS[0]) < 1e-3) & (np.abs(a[..., 1] - MISS[1]) < 1e-3)
    a[miss] = np.nan
    return a


def mask_collapsed(a: np.ndarray, k: int = 3) -> np.ndarray:
    """Augmented clips: train.augment moves the missing-point spot with the shear / rotation / scale it applies to the
    whole clip, so missing points no longer sit at MISS, but all of them in a clip share one exact position. Points
    whose (x, y) is shared by >= k points of the same frame are set to NaN (real joints never coincide exactly)."""
    a = a.copy()
    for t in range(len(a)):
        v = np.round(a[t], 5)
        _, inv, cnt = np.unique(v, axis=0, return_inverse=True, return_counts=True)
        a[t][cnt[inv.ravel()] >= k] = np.nan
    return a


def canonical(a: np.ndarray) -> tuple[np.ndarray, bool]:
    """Dominant hand -> the right-hand block (mirror the clip if the left wrist travels further)."""
    def travel(i):
        p = a[:, i]
        p = p[~np.isnan(p).any(-1)]
        return float(np.linalg.norm(np.diff(p, axis=0), axis=-1).sum()) if len(p) > 1 else 0.0
    if travel(LH[0]) > travel(RH[0]):
        b = a[:, MIRROR].copy()
        b[..., 0] *= -1
        return b, True
    return a, False


def load_npz_clip(path: Path, source: str, start=None, end=None) -> np.ndarray:
    d = ds.load_npz(path)
    w, h, fps = ds.geometry(d["meta"], source)
    x, _ = ds.prepare_clip(d["lm"], fps, w, h, start, end, d["t_ms"], d["vis"], LOADER)
    return model_frame(x)


def load_sources(fdmse_words: int, seed: int = 0) -> list[dict]:
    clips = []
    lm = ROOT / "data" / "landmarks"
    # PakSign, without the 11 test words
    test_words = {r["english_label"].strip().lower() for r in csv.DictReader(open(ROOT / "configs/paksign_words.csv",
                                                                               encoding="utf-8")) if r["decision"] == "use"}
    assert len(test_words) == 11, test_words
    for r in csv.DictReader(open(lm / "paksign/manifest.csv", encoding="utf-8")):
        if r["english_label"].strip().lower() in test_words:
            continue
        clips.append({"source": "PakSign", "sign": r["english_label"], "signer": r["signer"], "group": "",
                      "rep": r["repetition"], "a": load_npz_clip(lm / "paksign" / f"{r['sample']}.npz", "paksign")})
    # WLPSL: <word>/<n>.npz, 8 different people per word (ids not shared across words)
    for p in sorted((lm / "wlpsl").glob("*/*.npz")):
        clips.append({"source": "WLPSL", "sign": p.parent.name, "signer": f"{p.parent.name}#{p.stem}", "group": "man",
                      "rep": "1", "a": load_npz_clip(p, "wlpsl")})
    # our 100 words: dictionary takes 1 + 2, HFAD, Hassan
    sig = {r["word_id"]: r for r in csv.DictReader(open(ROOT / "results/analysis_m3/psl_signer_visual.csv", encoding="utf-8"))}
    pairs = ds.read_pairs(ROOT / "configs/test_pairs_100.csv", lm)
    train, test, _ = ds.build_examples(pairs, LOADER, with_test=True, log=lambda *a: None,
                                       split_overrides=ds.read_split_overrides(ROOT / "configs/split_overrides.csv"))
    for e in train:
        s = sig.get(str(e.word_id), {})
        clips.append({"source": "dictionary", "sign": str(e.word_id), "signer": s.get("signer_cluster", "?"),
                      "group": s.get("signer_group", ""), "rep": str(e.take), "a": model_frame(e.x)})
    for e in test:
        clips.append({"source": "HFAD", "sign": str(e.word_id), "signer": "hfad", "group": "", "rep": "1",
                      "a": model_frame(e.x)})
    for r in csv.DictReader(open(ROOT / "configs/hassan_test_pairs.csv", encoding="utf-8")):
        if not (r.get("word_id") or "").strip():
            continue
        p = lm / "hassan" / Path(r["npz_path"]).name
        clips.append({"source": "Hassan", "sign": r["word_id"], "signer": "hassan", "group": "", "rep": "1",
                      "a": load_npz_clip(p, "hassan", int(r["start_frame"]), int(r["end_frame"]))})
    # FDMSE reference (ISL, 20 signers): model-frame clips from the prep chunks
    man = json.loads((lm / "fdmse_prep/fdmse_prep_manifest.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(len(man["classes"]), size=fdmse_words, replace=False).tolist())
    for ch in man["chunks"]:
        with np.load(lm / "fdmse_prep" / ch, allow_pickle=False) as z:
            offs = np.concatenate([[0], np.cumsum(z["lens"])])
            for j, y in enumerate(z["y"]):
                if int(y) in keep:
                    x = z["X0"][offs[j]:offs[j + 1]].astype(np.float32).transpose(1, 0, 2)   # (2, T, 27)
                    clips.append({"source": "FDMSE", "sign": str(int(y)), "signer": str(z["pid"][j]), "group": "",
                                  "rep": "1", "a": model_frame(x)})
    for c in clips:
        c["a"], c["mirrored"] = canonical(c["a"])
    return clips


def augmented_copies(dict_clips: list[dict], k: int, seed: int = 0) -> list[dict]:
    """k copies of each dictionary take through the training augmentation (M5 rung C settings of
    configs/experiments/fdmse/fdmse_grid.yaml, random mirror off: it only swaps hands, which canonical() undoes).
    'signer' = the original take, so "same person twice" pairs below = original vs its augmented copy."""
    import torch

    from rumooz_ml import train as tr

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = tr.TrainConfig(shear_std=0.1, rotation_std=0.1, scale_std=0.1, time_stretch=0.2, aug_missing_xy=MISS,
                         mirror_p=0.0, stretch_p=0.5, stretch_std=0.1, bottom_crop_p=0.5, bottom_crop_y=(0.8, 2.2),
                         hand_drop_p=0.5, hand_drop_both_p=0.3, hand_drop_frac=(0.1, 0.6), jitter_std=0.01,
                         frame_drop_p=0.3, frame_drop_max=0.2)
    out = []
    for c in dict_clips:
        x = torch.from_numpy(np.nan_to_num(c["a"].transpose(2, 0, 1), nan=0.0)).float()
        miss = torch.from_numpy(np.isnan(c["a"]).any(-1))
        x[0][miss], x[1][miss] = MISS[0], MISS[1]
        key = f"{c['sign']}:{c['rep']}"
        out.append({**c, "source": "augmented dictionary", "signer": key, "rep": "0"})
        for r in range(k):
            out.append({**c, "source": "augmented dictionary", "signer": key, "rep": str(r + 1),
                        "a": canonical(mask_collapsed(model_frame(tr.augment(x.clone(), cfg))))[0]})
    return out


# ---------------------------------------------------------------------------------------------- per clip

def smooth(a: np.ndarray, k: int = 5) -> np.ndarray:
    """NaN-aware centred moving average over k frames (0.2 s at 25 fps) per point: removes extraction jitter (PakSign's
    points jitter far more than MediaPipe's), so speeds and paths compare across sources."""
    v = ~np.isnan(a)
    z = np.where(v, a, 0.0)
    ker = np.ones(k)
    num = np.apply_along_axis(lambda c: np.convolve(c, ker, "same"), 0, z)
    den = np.apply_along_axis(lambda c: np.convolve(c, ker, "same"), 0, v.astype(float))
    out = num / np.maximum(den, 1e-9)
    out[~v] = np.nan
    return out


def seg_len(a, i, j, q=90):
    d = np.linalg.norm(a[:, i] - a[:, j], axis=-1)
    d = d[~np.isnan(d)]
    return float(np.percentile(d, q)) if len(d) >= 3 else np.nan


def features(a: np.ndarray) -> dict:
    """Per-clip numbers in shoulder widths (sw) and seconds. 2D lengths shrink when a limb points at the camera, so a
    limb's length is its 90th-percentile projected length over the clip."""
    w = a[:, RH[0]]
    ok = ~np.isnan(w).any(-1)
    wd = w[ok]
    nd = a[:, LH[0]]
    nok = ~np.isnan(nd).any(-1)
    path = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=-1).sum()) if len(p) > 1 else 0.0  # noqa: E731
    sp = np.linalg.norm(np.diff(wd, axis=0), axis=-1) * FPS if len(wd) > 1 else np.array([np.nan])
    shoulders = np.nanmedian(np.linalg.norm(a[:, LSH] - a[:, RSH], axis=-1))
    mid_y = np.nanmedian((a[:, LSH, 1] + a[:, RSH, 1]) / 2)
    f = {"frames": len(a), "dur_s": len(a) / FPS, "hand_s": ok.sum() / FPS, "hand_rate": ok.mean(),
         "nondom_rate": nok.mean(), "shoulder_w": shoulders,
         "upper_arm": seg_len(a, RSH, REL), "forearm": seg_len(a, REL, RH[0]), "hand_len": seg_len(a, RH[0], RH[5]),
         "head_up": float(mid_y - np.nanmedian(a[:, NOSE, 1])),            # nose height above the shoulder line
         "wrist_x": np.nan, "wrist_y_up": np.nan, "extent_x": np.nan, "extent_y": np.nan, "path_per_s": np.nan,
         "peak_speed": np.nan, "two_hand": np.nan}
    if len(wd) >= 3:
        f.update(wrist_x=float(np.median(wd[:, 0])), wrist_y_up=float(mid_y - np.median(wd[:, 1])),
                 extent_x=float(np.ptp(np.percentile(wd[:, 0], [5, 95]))),
                 extent_y=float(np.ptp(np.percentile(wd[:, 1], [5, 95]))),
                 path_per_s=path(wd) / max(ok.sum() / FPS, 1e-6), peak_speed=float(np.percentile(sp, 95)),
                 two_hand=path(nd[nok]) / max(path(wd), 1e-6))
    return f


# ---------------------------------------------------------------------------------------------- pairs

def resample(seq: np.ndarray, n: int = N_RS) -> np.ndarray:
    t = np.linspace(0, len(seq) - 1, n)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(seq) - 1)
    return seq[i0] + (t - i0)[:, None] * (seq[i1] - seq[i0])


def streams(a: np.ndarray) -> dict | None:
    """Dominant-hand path (wrist xy) and handshape (9 points relative to the wrist / hand length) over the frames
    with the dominant hand, resampled to N_RS steps; None if the hand is seen in fewer than 5 frames."""
    ok = ~np.isnan(a[:, RH]).any(axis=(1, 2))
    if ok.sum() < 5:
        return None
    h = a[ok][:, RH]                                   # (n, 10, 2)
    wr = h[:, 0]
    size = np.median(np.linalg.norm(h[:, 5] - h[:, 0], axis=-1)) + 1e-6
    shape = ((h[:, 1:] - wr[:, None]) / size).reshape(len(h), -1)
    path = resample(wr)
    return {"path": path, "shape": resample(shape),
            "path_c": path - path.mean(0),                                      # (a) location removed
            "path_cs": (path - path.mean(0)) / (np.sqrt(((path - path.mean(0)) ** 2).sum(-1).mean()) + 1e-6)}  # (b)


def dtw_batch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """DTW cost (mean over the warping path's steps, Euclidean per step) for B pairs at once: A, B (P, n, d)."""
    P, n, _ = A.shape
    C = np.linalg.norm(A[:, :, None, :] - B[:, None, :, :], axis=-1)   # (P, n, n)
    D = np.full((P, n + 1, n + 1), np.inf)
    L = np.zeros((P, n + 1, n + 1))
    D[:, 0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            cand = np.stack([D[:, i - 1, j], D[:, i - 1, j - 1], D[:, i, j - 1]], 1)
            k = cand.argmin(1)
            lens = np.stack([L[:, i - 1, j], L[:, i - 1, j - 1], L[:, i, j - 1]], 1)
            D[:, i, j] = C[:, i - 1, j - 1] + cand[np.arange(P), k]
            L[:, i, j] = lens[np.arange(P), k] + 1
    return D[:, n, n] / L[:, n, n]


def pair_table(clips: list[dict], max_per_kind: int, seed: int = 0) -> list[dict]:
    """Pairs within one source: "same person twice" (same sign, same signer, other repetition), "two people, same
    sign", and random "same person, other sign" / "two people, other sign" pairs (baselines). Plus our 100 words
    across sources: dictionary vs HFAD vs Hassan (same sign, other people)."""
    rng = np.random.default_rng(seed)
    out = []
    by_src = defaultdict(list)
    for k, c in enumerate(clips):
        if c["st"] is not None:
            by_src[c["source"]].append(k)

    def cap(ps):
        return ps if len(ps) <= max_per_kind else [ps[t] for t in rng.choice(len(ps), max_per_kind, replace=False)]

    for src, idx in by_src.items():
        if src == "augmented dictionary":   # original take vs each of its augmented copies only
            orig = {clips[i]["signer"]: i for i in idx if clips[i]["rep"] == "0"}
            out += [{"source": src, "kind": "original vs augmented copy", "i": orig[clips[i]["signer"]], "j": i}
                    for i in idx if clips[i]["rep"] != "0" and clips[i]["signer"] in orig]
            continue
        by_sign = defaultdict(list)
        for i in idx:
            by_sign[clips[i]["sign"]].append(i)
        same_twice, two_same = [], []
        for ks in by_sign.values():
            for ii, i in enumerate(ks):
                for j in ks[ii + 1:]:
                    (same_twice if clips[i]["signer"] == clips[j]["signer"] else two_same).append((i, j))
        other = {"same person, other sign": [], "two people, other sign": []}
        tries = 0
        while min(len(v) for v in other.values()) < max_per_kind and tries < 60 * max_per_kind:
            tries += 1
            i, j = rng.choice(idx, 2, replace=False)
            if clips[i]["sign"] == clips[j]["sign"]:
                continue
            kind = "same person, other sign" if clips[i]["signer"] == clips[j]["signer"] else "two people, other sign"
            if len(other[kind]) < max_per_kind:
                other[kind].append((int(i), int(j)))
        for kind, ps in (("same person twice", same_twice), ("two people, same sign", two_same), *other.items()):
            out += [{"source": src, "kind": kind, "i": i, "j": j} for i, j in cap(ps)]
    ours = defaultdict(list)
    for k, c in enumerate(clips):
        if c["source"] in ("dictionary", "HFAD", "Hassan") and c["st"] is not None and c["rep"] in ("1", "2"):
            ours[c["sign"]].append(k)
    for ks in ours.values():
        for ii, i in enumerate(ks):
            for j in ks[ii + 1:]:
                if clips[i]["source"] != clips[j]["source"]:
                    out.append({"source": "ours: dictionary / HFAD / Hassan", "kind": "two people, same sign",
                                "i": i, "j": j})
    flat = [k for ks in ours.values() for k in ks]
    base, tries = [], 0
    while len(base) < max_per_kind and tries < 60 * max_per_kind:   # baseline: other word, other source
        tries += 1
        i, j = (int(t) for t in rng.choice(flat, 2, replace=False))
        if clips[i]["sign"] != clips[j]["sign"] and clips[i]["source"] != clips[j]["source"]:
            base.append({"source": "ours: dictionary / HFAD / Hassan", "kind": "two people, other sign", "i": i, "j": j})
    return out + base


def score_pairs(clips, pairs, batch=4000):
    for key in ("path", "path_c", "path_cs", "shape"):
        for s in range(0, len(pairs), batch):
            ch = pairs[s:s + batch]
            A = np.stack([clips[p["i"]]["st"][key] for p in ch])
            B = np.stack([clips[p["j"]]["st"][key] for p in ch])
            for p, v in zip(ch, dtw_batch(A, B)):
                p[key] = float(v)
    return pairs


# ---------------------------------------------------------------------------------------------- report

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fdmse-words", type=int, default=300)
    ap.add_argument("--max-pairs", type=int, default=3000, help="per source and pair kind")
    ap.add_argument("--aug-copies", type=int, default=5, help="augmented copies per dictionary take")
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis_signer_variation"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = load_sources(a.fdmse_words)
    clips += augmented_copies([c for c in clips if c["source"] == "dictionary"], a.aug_copies)
    for c in clips:
        sm = smooth(c["a"])
        c["f"] = features(sm)
        c["st"] = streams(sm)
    print({s: sum(c["source"] == s for c in clips) for s in sorted({c["source"] for c in clips})}, flush=True)
    keys = list(clips[0]["f"])
    with open(out / "clips_features.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "source", "sign", "signer", "group", "rep", "mirrored", *keys])
        for k, c in enumerate(clips):
            w.writerow([k, c["source"], c["sign"], c["signer"], c["group"], c["rep"], int(c["mirrored"]),
                        *[round(float(c["f"][k]), 4) for k in keys]])
    pairs = score_pairs(clips, pair_table(clips, a.max_pairs))
    with open(out / "pairs_dtw.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["source", "kind", "i", "j", "sign_i", "sign_j", "signer_i", "signer_j",
                                          "path", "path_c", "path_cs", "shape"])
        w.writeheader()
        for p in pairs:
            ci, cj = clips[p["i"]], clips[p["j"]]
            w.writerow({"source": p["source"], "kind": p["kind"], "i": p["i"], "j": p["j"],
                        "sign_i": ci["sign"], "sign_j": cj["sign"],
                        "signer_i": ci["signer"], "signer_j": cj["signer"],
                        **{k: round(p[k], 4) for k in ("path", "path_c", "path_cs", "shape")}})
    print(f"{len(clips)} clips, {len(pairs)} pairs -> {out}", flush=True)


if __name__ == "__main__":
    main()
