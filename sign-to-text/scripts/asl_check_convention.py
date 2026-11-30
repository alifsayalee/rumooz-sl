"""Check GISLR (Kaggle asl-signs) against our PSL / HFAD / INCLUDE files: left/right convention and frame aspect.

    .venv\\Scripts\\python scripts\\asl_check_convention.py --gislr data/external/asl_signs/sample/asl-signs
        [--psl-limit 60] [--out results/m4_asl_convention.json]

Per source it reports, over sequences:
  * handedness: share of frames with the left / right hand detected, and the share of sequences whose
    dominant hand (more frames detected, ties broken by wrist path length) is the RIGHT hand;
  * pose geometry: share of frames with l_shoulder x > r_shoulder x (a person facing the camera in a
    non-flipped image; a coordinate flip x -> 1 - x without relabelling would invert it);
  * proportions: median of shoulder width (x units) / eye-to-shoulder height (y units) in image-normalised
    coordinates, and the same ratio after the known-frame correction (x W/H) for sources with a known frame.
    The GISLR frame aspect W/H is then estimated as ratio_px(reference) / ratio_norm(GISLR).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml import asl_data as asl, dataset as ds  # noqa: E402
from rumooz_ml.landmarks import LHAND, P, RHAND  # noqa: E402


def seq_stats(lm: np.ndarray) -> dict | None:
    xy = lm[:, :75, :2]
    lh = ~np.isnan(xy[:, LHAND, 0]).all(1)
    rh = ~np.isnan(xy[:, RHAND, 0]).all(1)
    ls, rs = xy[:, P["l_shoulder"]], xy[:, P["r_shoulder"]]
    ok = np.isfinite(ls).all(1) & np.isfinite(rs).all(1)
    if ok.sum() == 0:
        return None
    eyes = (xy[:, 2] + xy[:, 5]) / 2
    mid = (ls + rs) / 2
    sw = np.abs(ls[:, 0] - rs[:, 0])
    nh = mid[:, 1] - eyes[:, 1]
    good = ok & np.isfinite(nh) & (nh > 1e-4)

    def path(w):
        d = np.diff(w, axis=0)
        return float(np.nansum(np.linalg.norm(d, axis=1)))

    lpath, rpath = path(xy[:, P["l_wrist"]]), path(xy[:, P["r_wrist"]])
    if lh.sum() != rh.sum():
        right_dom = bool(rh.sum() > lh.sum())
    else:
        right_dom = bool(rpath >= lpath)
    return {"lh": float(lh.mean()), "rh": float(rh.mean()), "right_dominant": right_dom,
            "shoulder_order": float((ls[ok, 0] > rs[ok, 0]).mean()),
            "ratio_norm": float(np.median(sw[good] / nh[good])) if good.any() else float("nan"),
            "lwrist_path": lpath, "rwrist_path": rpath}


def summarise(rows: list[dict], wh: float | None) -> dict:
    r = np.array([x["ratio_norm"] for x in rows])
    r = r[np.isfinite(r)]
    out = {"n": len(rows), "lh_frames": float(np.mean([x["lh"] for x in rows])),
           "rh_frames": float(np.mean([x["rh"] for x in rows])),
           "right_dominant_share": float(np.mean([x["right_dominant"] for x in rows])),
           "shoulder_order_l_gt_r": float(np.mean([x["shoulder_order"] for x in rows])),
           "ratio_norm_median": float(np.median(r)) if len(r) else float("nan"),
           "ratio_norm_iqr": [float(np.percentile(r, 25)), float(np.percentile(r, 75))] if len(r) else None}
    if wh is not None:
        out["frame_w_over_h"] = wh
        out["ratio_px_median"] = out["ratio_norm_median"] * wh
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gislr", default=str(ROOT / "data/external/asl_signs/sample/asl-signs"))
    ap.add_argument("--landmarks", default=str(ROOT / "data/landmarks"))
    ap.add_argument("--include", default=str(ROOT / "data/external/openhands_poses/INCLUDE/Pose_Signs"))
    ap.add_argument("--psl-limit", type=int, default=80)
    ap.add_argument("--include-limit", type=int, default=150)
    ap.add_argument("--out", default=str(ROOT / "results/m4_asl_convention.json"))
    a = ap.parse_args()

    res, per = {}, {}
    # GISLR
    g_rows, by_signer = [], {}
    for f in sorted(Path(a.gislr).rglob("*.parquet")):
        lm, _ = asl.read_parquet(f)
        s = seq_stats(lm)
        if s:
            s["participant"] = f.parent.name
            g_rows.append(s)
            by_signer.setdefault(f.parent.name, []).append(s["right_dominant"])
    res["gislr"] = summarise(g_rows, None)
    res["gislr"]["right_dominant_by_signer"] = {k: float(np.mean(v)) for k, v in sorted(by_signer.items())}
    per["gislr"] = g_rows
    # PSL dictionary and HFAD npz (known frames)
    for src, pattern in (("psl_dictionary", "psl_dictionary/*/*.npz"), ("hfad", "hfad/*.npz")):
        files = sorted(Path(a.landmarks).glob(pattern))
        if a.psl_limit and len(files) > a.psl_limit:
            files = files[:: max(1, len(files) // a.psl_limit)][: a.psl_limit]
        rows, whs = [], []
        for f in files:
            d = ds.load_npz(f)
            w, h, _ = ds.geometry(d["meta"], src)
            s = seq_stats(d["lm"])
            if s:
                rows.append(s)
                whs.append(w / h)
        if rows:
            res[src] = summarise(rows, float(np.median(whs)))
    # INCLUDE (OpenHands pickles: x * H, y * W of a 1920x1080 frame)
    inc = sorted(Path(a.include).rglob("*.pkl")) if Path(a.include).exists() else []
    if inc:
        inc = inc[:: max(1, len(inc) // a.include_limit)][: a.include_limit]
        rows = []
        for f in inc:
            k = ds.load_openhands_pickle(f)[:, :, :2].copy()
            k[(k == 0).all(-1)] = np.nan
            k[..., 0] /= 1080.0
            k[..., 1] /= 1920.0
            lm = np.full((len(k), 543, 3), np.nan, np.float32)
            lm[:, :75, :2] = k
            s = seq_stats(lm)
            if s:
                rows.append(s)
        if rows:
            res["include"] = summarise(rows, 1920 / 1080)
    refs = [res[s]["ratio_px_median"] for s in ("psl_dictionary", "hfad", "include") if s in res]
    if refs and np.isfinite(res["gislr"]["ratio_norm_median"]):
        ref = float(np.median(refs))
        res["gislr"]["estimated_frame_w_over_h"] = ref / res["gislr"]["ratio_norm_median"]
        res["gislr"]["reference_ratio_px"] = ref
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
