"""Reviewer's independent data check of the aug_arm files (points only, numpy; one file at a time). Does not import
the experiment's scripts. 23 Nov 2026."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
LM = ROOT / "data" / "landmarks"
KAG = ROOT / "kaggle_upload" / "rumooz-psl-landmarks"
rows = list(csv.DictReader(open(ROOT / "configs" / "arm_offsets.csv", encoding="utf-8")))
P = json.load(open(ROOT / "results" / "analysis_phone_gap" / "calibration" / "params.json", encoding="utf-8"))
SM = P["set_medians"]
EL = (13, 14)
rep = {"n_train": 0, "n_test": 0, "problems": [], "max_delta_err_px_sw": 0.0, "max_f16_resid": 0.0}


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def my_delta(src_lm, s, e, w, h, off):
    """Expected normalised delta per elbow (13, 14) from my own reading of plan §4."""
    xy = src_lm[s:e + 1, :75, :2].astype(np.float64)
    px = xy.copy(); px[..., 0] *= w; px[..., 1] *= h
    sw = np.linalg.norm(px[:, 11] - px[:, 12], axis=-1); sw = float(np.median(sw[np.isfinite(sw)]))
    trav = {}
    for side, wr in (("left", 15), ("right", 16)):
        trav[side] = float(np.nansum(np.linalg.norm(np.diff(px[:, wr], axis=0), axis=-1)))
    dom = "left" if trav["left"] > trav["right"] else "right"
    d = np.zeros((2, 2))
    for i, (side, sh, other) in enumerate((("left", 11, 12), ("right", 12, 11))):
        role = "dom" if side == dom else "non"
        sg = np.sign(np.nanmedian(px[:, sh, 0] - px[:, other, 0]))
        sg = 1.0 if (sg == 0 or not np.isfinite(sg)) else sg
        o = off[role]
        d[i] = (sw * o[0] * sg / w, sw * o[1] / h)
    return d, dom, sw


draws = {}
for r in rows:
    src, dst = LM / r["src_npz"], LM / r["npz_path"]
    a, b = load(src), load(dst)
    pr = []
    if set(a) != set(b):
        pr.append(f"keys {sorted(a)} vs {sorted(b)}")
    for k in a:
        if k == "lm" or k not in b:
            continue
        if a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f"):
            pr.append(f"key {k} differs")
    L0, L1 = a["lm"], b["lm"]
    if L0.dtype != L1.dtype or L0.shape != L1.shape:
        pr.append(f"lm {L0.dtype}{L0.shape} vs {L1.dtype}{L1.shape}")
    if not np.isnan(L1[:, 75:]).all():
        pr.append("face rows not all NaN")
    m = np.ones(L0[:, :75].shape, bool); m[:, [13, 14], :2] = False
    if not np.array_equal(L0[:, :75][m], L1[:, :75][m], equal_nan=True):
        pr.append("a non-elbow value of the first 75 points changed")
    if not np.array_equal(np.isnan(L0[:, [13, 14], :2]), np.isnan(L1[:, [13, 14], :2])):
        pr.append("elbow NaN pattern changed")
    s = int(r["start_frame"]) if r["start_frame"] else 0
    e = int(r["end_frame"]) if r["end_frame"] else len(L0) - 1
    w, h = int(r["width"]), int(r["height"])
    off = {"dom": (float(r["dom_out"]), float(r["dom_down"])), "non": (float(r["non_out"]), float(r["non_down"]))}
    d, dom, sw = my_delta(L0, s, e, w, h, off)
    rec = np.array([[float(r["dx_left"]), float(r["dy_left"])], [float(r["dx_right"]), float(r["dy_right"])]])
    if dom != r["dominant"]:
        pr.append(f"dominant {dom} vs recorded {r['dominant']}")
    if abs(sw - float(r["sw_px"])) > 1e-3:
        pr.append(f"sw {sw} vs {r['sw_px']}")
    err = np.abs(d - rec).max()
    rep["max_delta_err_px_sw"] = max(rep["max_delta_err_px_sw"], float(err))
    if err > 1e-6:          # offsets CSV holds offsets to 6 decimals: ~1e-7 differences are print rounding
        pr.append(f"my delta differs from recorded by {err}")
    # actual stored change vs expected: float16 rounding of (x16 + d) only
    exp = (L0[:, [13, 14], :2].astype(np.float64) + d[None]).astype(np.float16).astype(np.float64)
    got = L1[:, [13, 14], :2].astype(np.float64)
    fin = np.isfinite(exp)
    if not np.array_equal(exp[fin], got[fin]):
        pr.append("stored elbows are not float16(source + delta)")
    rep["max_f16_resid"] = max(rep["max_f16_resid"], float(np.nanmax(np.abs(got - L0[:, [13, 14], :2].astype(np.float64) - d[None]))))
    # z of the elbows unchanged (covered by mask), frames kept: lengths equal (shape check)
    if r["kind"] == "train":
        rep["n_train"] += 1
        draws[(r["set"], r["copy"], r["word_id"])] = (float(r["draw_a"]), float(r["draw_b"]) if r["draw_b"] else None, off)
        # the copy's frames equal st_dup_takes' frames: checked below
    else:
        rep["n_test"] += 1
        base = r["set"].replace("_elb", "")
        pk, cl = SM["paksign"], SM[base]
        want = {ro: (round(pk[f"elbow_{ro}_rest_out"] - cl[f"elbow_{ro}_rest_out"], 4),
                     round(pk[f"elbow_{ro}_rest_down"] - cl[f"elbow_{ro}_rest_down"], 4)) for ro in ("dom", "non")}
        for ro in ("dom", "non"):
            if max(abs(want[ro][0] - off[ro][0]), abs(want[ro][1] - off[ro][1])) > 1.5e-4:
                pr.append(f"elb offset {ro} {off[ro]} vs PakSign-{base} {want[ro]}")
    if pr:
        rep["problems"].append((r["npz_path"], pr))

# draw rule, recomputed independently
dupr = list(csv.DictReader(open(ROOT / "configs" / "st_dup_takes.csv", encoding="utf-8")))
vec = {ro: (SM["paksign"][f"elbow_{ro}_rest_out"] - SM["dictionary"][f"elbow_{ro}_rest_out"],
            SM["paksign"][f"elbow_{ro}_rest_down"] - SM["dictionary"][f"elbow_{ro}_rest_down"]) for ro in ("dom", "non")}
rep["pak_vec"] = vec
bad_draw = 0
sym = []
for (fam, copy, wid), (da, db, off) in draws.items():
    c = int(copy)
    rng = np.random.default_rng([20261123, 11 if fam == "arm_sym" else 12, int(wid)] + ([c] if c > 1 else []))
    if fam == "arm_sym":
        u = rng.uniform(-0.3, 0.3, 2)
        ok = abs(u[0] - da) < 1e-6 and abs(u[1] - db) < 1e-6 and off["dom"] == off["non"] and abs(off["dom"][0] - u[0]) < 1e-6
        sym.append((c, wid, u[0], u[1]))
    else:
        s_ = rng.uniform(0, 1.5)
        ok = abs(s_ - da) < 1e-6 and all(abs(off[ro][k] - s_ * vec[ro][k]) < 2e-6 for ro in ("dom", "non") for k in (0, 1))
    bad_draw += not ok
rep["draw_rule_mismatches"] = bad_draw
S = np.array([[x[2], x[3]] for x in sym])
rep["sym_draws"] = {"n_copies": len(sym), "min": S.min(0).tolist(), "max": S.max(0).tolist(), "mean": S.mean(0).tolist(),
                    "median": np.median(S, 0).tolist(), "share_positive": (S > 0).mean(0).tolist()}
# KS against U(-0.3, 0.3) for all 600 components
v = np.sort(S.ravel()); n = len(v); F = (v + 0.3) / 0.6
rep["sym_ks_D"] = float(max(np.max(np.arange(1, n + 1) / n - F), np.max(F - np.arange(n) / n)))
rep["sym_ks_crit_5pct"] = 1.36 / np.sqrt(n)
by = {c: {w: (a, b) for cc, w, a, b in sym if cc == c} for c in (1, 2, 3)}
ws = sorted(by[1])
cor = {}
for c1, c2 in ((1, 2), (1, 3), (2, 3)):
    x = np.array([by[c1][w] for w in ws]); y = np.array([by[c2][w] for w in ws])
    cor[f"{c1}-{c2}"] = [float(np.corrcoef(x[:, k], y[:, k])[0, 1]) for k in (0, 1)]
    cor[f"{c1}-{c2}_identical_pairs"] = int(np.sum(np.all(np.isclose(x, y), 1)))
rep["copy_independence_corr"] = cor

# lists: sym3 / dup3 rows, frames, words versus st_dup_takes
def rd(p):
    return list(csv.DictReader(open(ROOT / p, encoding="utf-8")))
d3, s3 = rd("configs/arm_train_dup3.csv"), rd("configs/arm_train_sym3.csv")
key = lambda r: (r["word_id"], r["start_frame"], r["end_frame"], r["english_label"], r["signer"])
rep["dup3_vs_sym3_same_word_frames"] = [key(a) for a in d3] == [key(b) for b in s3]
rep["dup3_is_st_dup_x3"] = [(r["npz_path"], key(r)) for r in d3] == [(r["npz_path"], key(r)) for r in dupr] * 3
rep["sym3_sources"] = all(b["npz_path"].split("/", 2)[2] == a["npz_path"] for a, b in zip(d3, s3)) and \
    [b["npz_path"].split("/")[1] for b in s3] == ["sym"] * 100 + ["sym2"] * 100 + ["sym3"] * 100
offmap = {r["npz_path"]: r for r in rows}
rep["copy_frames_equal_list_frames"] = all(offmap[b["npz_path"]]["start_frame"] == b["start_frame"] and
                                           offmap[b["npz_path"]]["end_frame"] == b["end_frame"] for b in s3)

# Kaggle copy of the dictionary (what dup / dup3 read on Kaggle) vs the local source the copies were made from
man = {f["path"]: f for f in json.load(open(KAG / "parts_manifest.json", encoding="utf-8"))["files"]}
kag_ok, kag_missing, kag_hash_bad, kag_diff = 0, 0, 0, []
for r in dupr:
    p = r["npz_path"].replace("data/landmarks/", "")
    kp = KAG / p
    if not kp.is_file():
        kag_missing += 1
        continue
    if hashlib.sha256(kp.read_bytes()).hexdigest() != man.get(p, {}).get("sha256"):
        kag_hash_bad += 1
    a, b = load(LM / p), load(kp)
    same = set(a) == set(b) and a["lm"].dtype == b["lm"].dtype and np.array_equal(a["lm"][:, :75], b["lm"][:, :75], equal_nan=True) \
        and all(np.array_equal(a[k], b[k]) for k in a if k != "lm")
    if same:
        kag_ok += 1
    else:
        kag_diff.append(p)
rep["kaggle_dictionary_vs_local_source"] = {"identical_first75_and_keys": kag_ok, "missing_in_staging": kag_missing,
                                             "sha_mismatch_vs_parts_manifest": kag_hash_bad, "differ": kag_diff[:5],
                                             "n_differ": len(kag_diff)}

# elbow test lists: same rows / frames / words as the clean twins, sources = the frozen test clips
tw = {"configs/arm_test_hfad_elb.csv": None, "configs/arm_test_hassan_elb.csv": "configs/hassan_test_pairs.csv",
      "configs/arm_test_p205_elb.csv": "configs/rep_test_p205.csv"}
tl = {}
for e, c in tw.items():
    E = rd(e)
    if c is None:
        C = [{"word_id": r["word_id"], "npz_path": "hfad/" + Path(r["hfad_path"]).with_suffix(".npz").name,
              "start_frame": "", "end_frame": ""} for r in rd("configs/test_pairs_100.csv")]
    else:
        C = [dict(r, npz_path=r["npz_path"].replace("data/landmarks/", "")) for r in rd(c)]
    tl[e] = (len(E), len(C), all(a["word_id"] == b["word_id"] and a["npz_path"] == "aug_arm/elb/" + b["npz_path"]
                                 and (a["start_frame"] or "") == (b.get("start_frame") or "")
                                 and (a["end_frame"] or "") == (b.get("end_frame") or "") for a, b in zip(E, C)))
rep["elb_lists_vs_clean"] = tl
rep["problems_n"] = len(rep["problems"])
rep["problems"] = rep["problems"][:10]
out = Path(__file__).resolve().parent / "data_check.json"
out.write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep, indent=1, default=str))
