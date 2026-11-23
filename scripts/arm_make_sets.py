r"""Shifted copies, training lists and test lists of the arm-position experiment (docs/ml/ARM_AUG_PLAN.md §3, §5).
Points only: no model, no score.

    .venv\Scripts\python -I scripts\arm_make_sets.py            (writes; NEVER after the freeze lines: file bytes change)
    .venv\Scripts\python -I scripts\arm_make_sets.py --check    (read-only: recompute in memory, compare, write nothing)

Training (extra_train lists of the grid; scripts/arm_common.py ARMS). The copied clip of every word is the clip that
configs/st_dup_takes.csv adds (take 1 of the grid's 2-shot dictionary draw, same start / end frames):
  data/landmarks/aug_arm/sym/<dictionary path>   take-1 file with both pose elbows moved by one draw per word,
                                                 (outward, down) ~ U(-0.30, 0.30)^2 shoulder widths (arm `arm_sym`)
  data/landmarks/aug_arm/pak/<dictionary path>   the same file moved by s x (PakSign's median rest elbow position -
                                                 the dictionary's), s ~ U(0, 1.5) per word, per role (arm `arm_pak`)
  data/landmarks/aug_arm/sym2/..., aug_arm/sym3/...   copies 2 and 3 of the same take-1 file, each with its own
                                                 arm_sym draw (seed [20261123, 11, word, copy]) (arm `arm_sym3`)
  configs/arm_train_sym.csv, configs/arm_train_pak.csv   st_dup_takes.csv row by row with the path of the copy
  configs/arm_train_dup3.csv                     st_dup_takes.csv three times, unchanged (300 rows; arm `dup3`)
  configs/arm_train_sym3.csv                     three blocks of 100: copies sym, sym2, sym3 (300 rows; `arm_sym3`)
Test (eval.extra_test_sets):
  data/landmarks/aug_arm/elb/<test path>         HFAD-old 100, Hassan 41, person205 100 with the phone-gap
                                                 diagnostic's elbow step (gap_transforms.shift_elbows, the set's own
                                                 offsets from results/analysis_phone_gap/calibration/params.json)
  configs/arm_test_hfad_elb.csv, arm_test_hassan_elb.csv, arm_test_p205_elb.csv   the clean lists with those paths
  configs/arm_test_paksign_cut.csv               the 273 PakSign clips with start / end from rule R1
                                                 (gap_transforms.trim_to_sign, rest pose pooled per PakSign person,
                                                 as the diagnostic's "trim" variant); same files, no new data
Record: configs/arm_offsets.csv, one row per new file (source, frames, dominant side, shoulder width, draws, offsets in
shoulder widths, the normalised delta added to each elbow). Every copy is checked against the diagnostic's in-memory
transform (float16 storage only). Prints aggregate numbers only (no per-clip PakSign number).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import arm_common as ac  # noqa: E402
import gap_common as gc  # noqa: E402
import gap_transforms as gt  # noqa: E402
import rep_common as rc  # noqa: E402

OFF_FIELDS = ["kind", "set", "copy", "used_by", "seed", "word_id", "english_label", "src_npz", "npz_path", "start_frame",
              "end_frame", "dominant", "sw_px", "width", "height", "draw_a", "draw_b", "dom_out", "dom_down", "non_out",
              "non_down", "dx_left", "dy_left", "dx_right", "dy_right"]


def _off_row(kind, name, r, src, dst, info, off, draw, copy="", used_by="", seed="") -> dict:
    return {"kind": kind, "set": name, "copy": copy, "used_by": used_by, "seed": seed,
            "word_id": r["word_id"], "english_label": r["english_label"], "src_npz": src,
            "npz_path": dst, "start_frame": r.get("start_frame", ""), "end_frame": r.get("end_frame", ""),
            "dominant": info["dominant"], "sw_px": f"{info['sw_px']:.4f}", "width": info["width"],
            "height": info["height"], "draw_a": f"{draw['a']:.6f}", "draw_b": "" if draw["b"] != draw["b"] else
            f"{draw['b']:.6f}", "dom_out": f"{off['dom'][0]:.6f}", "dom_down": f"{off['dom'][1]:.6f}",
            "non_out": f"{off['non'][0]:.6f}", "non_down": f"{off['non'][1]:.6f}",
            **{k: f"{info[k]:.8f}" for k in ("dx_left", "dy_left", "dx_right", "dy_right")}}


def training_copies(lm: Path = ac.LANDMARKS, P: dict | None = None) -> tuple[dict, list[dict]]:
    """-> ({list path: rows}, offsets rows): one shifted file per (copy folder, word) of st_dup_takes.csv's clips
    (sym, sym2, sym3: arm_sym draws with copy index 1-3; pak: arm_pak draws), and the extra lists of every arm except
    dup (whose list is st_dup_takes.csv itself): arm_sym, arm_pak, dup3 (take 1 three times, unchanged), arm_sym3."""
    P = P or ac.load_params()
    vec = ac.pak_vector(P)
    dup = rc.read_rows("configs/st_dup_takes.csv")
    assert len(dup) == 100 and len({r["word_id"] for r in dup}) == 100 and len({r["npz_path"] for r in dup}) == 100
    offs = []
    for kind, (family, copy) in ac.SHIFT_KINDS.items():
        used_by = " ".join(a for a, bl in ac.COPIES.items() if any(b[0] == kind for b in bl))
        for r in dup:
            src = rc.rel_npz(r["npz_path"])
            assert src.startswith("psl_dictionary/"), src
            off, draw = ac.draw_offset(family, r["word_id"], vec, copy)
            dst = ac.shifted_path(kind, src)
            info = ac.shift_file(lm / src, lm / dst, r["start_frame"], r["end_frame"], "psl_dictionary", off)
            seed = [ac.ARM_SEED, ac.ARM_CODE[family], int(r["word_id"])] + ([copy] if copy > 1 else [])
            offs.append(_off_row("train", family, r, src, dst, info, off, draw, copy, used_by,
                                 " ".join(map(str, seed))))
    lists = {ac.ARMS[a][2]: ac.block_rows(a) for a in ac.ARMS if a not in ("ctrl", "dup")}
    assert ac.block_rows("dup") == [{**{k: r[k] for k in ac.FIELDS}, "npz_path": rc.rel_npz(r["npz_path"])} for r in dup]
    return lists, offs


def elbow_test_sets(lm: Path = ac.LANDMARKS, P: dict | None = None) -> tuple[dict, list[dict], float]:
    """-> ({list path: rows}, offsets rows, largest |difference| to the diagnostic's in-memory elbow step)."""
    P = P or ac.load_params()
    lists, offs, worst = {}, [], 0.0
    for name, base in ac.ELB.items():
        e = gc.forward_params(P, base)["elbow"]
        off = {"dom": tuple(e["dom"]), "non": tuple(e["non"])}
        rows = []
        for r in rc.test_rows(base):
            src = rc.rel_npz(r["npz_path"])
            dst = ac.shifted_path("elb", src)
            info = ac.shift_file(lm / src, lm / dst, r.get("start_frame"), r.get("end_frame"), rc.TEST_SETS[base][2], off)
            signer = rc.TEST_SETS[base][3]
            new = {"word_id": r["word_id"], "english_label": r["english_label"], "npz_path": dst,
                   "start_frame": r.get("start_frame") or "", "end_frame": r.get("end_frame") or "", "signer": signer}
            rows.append(new)
            offs.append(_off_row("test", name, new, src, dst, info, off, {"a": float("nan"), "b": float("nan")}))
            want = gc.apply_forward(gc.load_raw(dict(r, npz_path=src), base, lm), ("f",), gc.forward_params(P, base),
                                    np.random.default_rng(0))["xy"]
            got = gc.load_raw(new, base, lm)["xy"]
            both = np.isfinite(want) & np.isfinite(got)
            if not np.array_equal(np.isfinite(want), np.isfinite(got)):
                raise SystemExit(f"{dst}: missing points differ from the diagnostic's elbow step")
            worst = max(worst, float(np.max(np.abs(want[both] - got[both]))) if both.any() else 0.0)
        lists[ac.TEST_SETS[name][0]] = rows
    return lists, offs, worst


def paksign_cut(lm: Path = ac.LANDMARKS, P: dict | None = None) -> tuple[list[dict], dict]:
    """-> (rows of configs/arm_test_paksign_cut.csv, aggregate summary). Rule R1 exactly as the diagnostic's "trim"
    variant: gap_transforms.trim_to_sign on the unchanged clip, rest pose pooled over that PakSign person's clips."""
    P = P or ac.load_params()
    rows = rc.test_rows("paksign")
    assert len(rows) == 273
    refs = gc.pak_rest_refs(rows, lm)
    out, kept, fallback = [], [], 0
    for r in rows:
        assert not str(r.get("start_frame") or "").strip() and not str(r.get("end_frame") or "").strip(), r
        c = gc.load_raw(r, "paksign", lm)
        _, tr = gt.trim_to_sign(c, refs[r["signer"]], P["reverse"]["min_keep"])
        out.append({**{k: r[k] for k in ac.FIELDS if k not in ("start_frame", "end_frame")},
                    "start_frame": tr["start"], "end_frame": tr["end"]})
        kept.append((tr["end"] - tr["start"] + 1) / len(c["xy"]))
        fallback += tr["method"] == "whole_fallback"
    return out, {"clips": len(out), "median_kept": float(np.median(kept)), "min_kept": float(np.min(kept)),
                 "whole_fallbacks": fallback}


def _same_arrays(a: dict, b: dict) -> list[str]:
    bad = [f"keys {sorted(a)} vs {sorted(b)}"] if set(a) != set(b) else []
    for k in set(a) & set(b):
        x, y = a[k], b[k]
        if x.dtype != y.dtype or x.shape != y.shape:
            bad.append(f"{k}: {x.dtype}{x.shape} vs {y.dtype}{y.shape}")
        elif not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
            bad.append(f"{k}: values differ")
    return bad


def _rows(path: str) -> list[dict]:
    return [{k: str(r.get(k) or "") for k in ac.FIELDS} for r in rc.read_rows(path)]


def check(lm: Path = ac.LANDMARKS) -> int:
    """Read-only (review M4): recompute every aug_arm copy in memory from its source file and its offset (the offsets
    are recomputed from the seeds / params.json and must equal configs/arm_offsets.csv), compare the arrays with the
    file on disk, and compare every list with its recomputation. Writes nothing. -> number of problems."""
    P = ac.load_params()
    vec = ac.pak_vector(P)
    rec = {r["npz_path"]: r for r in rc.read_rows(ac.OFFSETS_CSV)}
    probs, n_files, want_paths = [], 0, set()

    def one(src, dst, start, end, source, off):
        nonlocal n_files
        want_paths.add(dst)
        r = rec.get(dst)
        if r is None:
            probs.append(f"{dst}: not in {ac.OFFSETS_CSV}")
            return
        got_off = (float(r["dom_out"]), float(r["dom_down"]), float(r["non_out"]), float(r["non_down"]))
        if max(abs(x - y) for x, y in zip(got_off, (*off["dom"], *off["non"]))) > 6e-7 or r["src_npz"] != src:
            probs.append(f"{dst}: recorded offset / source differ from the recomputation")
        arrays, info = ac.shift_arrays(lm / src, start, end, source, off)
        with np.load(lm / dst, allow_pickle=False) as z:
            disk = {k: z[k] for k in z.files}
        probs.extend(f"{dst}: {b}" for b in _same_arrays(arrays, disk))
        if max(abs(info[k] - float(r[k])) for k in ("dx_left", "dy_left", "dx_right", "dy_right")) > 6e-9                 or info["dominant"] != r["dominant"]:
            probs.append(f"{dst}: recorded delta / dominant side differ from the recomputation")
        n_files += 1

    dup = rc.read_rows("configs/st_dup_takes.csv")
    for kind, (family, copy) in ac.SHIFT_KINDS.items():
        for r in dup:
            src = rc.rel_npz(r["npz_path"])
            one(src, ac.shifted_path(kind, src), r["start_frame"], r["end_frame"], "psl_dictionary",
                ac.draw_offset(family, r["word_id"], vec, copy)[0])
    elb_rows = {}
    for name, base in ac.ELB.items():
        e = gc.forward_params(P, base)["elbow"]
        off = {"dom": tuple(e["dom"]), "non": tuple(e["non"])}
        rows = []
        for r in rc.test_rows(base):
            src = rc.rel_npz(r["npz_path"])
            dst = ac.shifted_path("elb", src)
            one(src, dst, r.get("start_frame"), r.get("end_frame"), rc.TEST_SETS[base][2], off)
            rows.append({"word_id": r["word_id"], "english_label": r["english_label"], "npz_path": dst,
                         "start_frame": str(r.get("start_frame") or ""), "end_frame": str(r.get("end_frame") or ""),
                         "signer": rc.TEST_SETS[base][3]})
        elb_rows[ac.TEST_SETS[name][0]] = rows
    if set(rec) != want_paths:
        probs.append(f"{ac.OFFSETS_CSV} lists {len(set(rec) - want_paths)} files no rule makes")
    if sorted(ac.data_files_used()) != sorted(want_paths):
        probs.append("the lists use other aug_arm files than the rules make")
    for a in ac.COPIES:
        if a == "dup":
            continue
        want = [{k: str(v) for k, v in r.items()} for r in ac.block_rows(a)]
        if _rows(ac.ARMS[a][2]) != want:
            probs.append(f"{ac.ARMS[a][2]} differs from its recomputation")
    for path, rows in elb_rows.items():
        if _rows(path) != rows:
            probs.append(f"{path} differs from its recomputation")
    cut, _ = paksign_cut(lm, P)
    if _rows("configs/arm_test_paksign_cut.csv") != [{k: str(r[k]) for k in ac.FIELDS} for r in cut]:
        probs.append("configs/arm_test_paksign_cut.csv differs from its recomputation (rule R1)")
    for x in probs[:20]:
        print("DIFFERENCE " + x)
    print(f"check: {n_files} aug_arm files recomputed in memory and compared with the files on disk (all arrays), "
          f"{len(ac.COPIES) - 1 + len(elb_rows) + 1} lists recomputed; {len(probs)} difference(s); nothing written")
    return len(probs)


def main() -> None:
    P = ac.load_params()
    vec = ac.pak_vector(P)
    print(f"arm_pak vector (PakSign - dictionary median rest elbow, shoulder widths, (outward, down)): "
          f"dom ({vec['dom'][0]:+.5f}, {vec['dom'][1]:+.5f}), non ({vec['non'][0]:+.5f}, {vec['non'][1]:+.5f})")
    tl, offs = training_copies(ac.LANDMARKS, P)
    el, offs_t, worst = elbow_test_sets(ac.LANDMARKS, P)
    cut, summ = paksign_cut(ac.LANDMARKS, P)
    for path, rows in {**tl, **el, "configs/arm_test_paksign_cut.csv": cut}.items():
        ac.write_csv(path, rows)
        print(f"{path}: {len(rows)} clips")
    ac.write_csv(ac.OFFSETS_CSV, offs + offs_t, OFF_FIELDS)
    print(f"{ac.OFFSETS_CSV}: {len(offs) + len(offs_t)} rows")
    for kind, (fam, copy) in ac.SHIFT_KINDS.items():
        o = np.array([[float(x["dom_out"]), float(x["dom_down"]), float(x["non_out"]), float(x["non_down"])]
                      for x in offs if x["npz_path"].startswith(f"{ac.AUG_DIR}/{kind}/")])
        print(f"{kind} ({fam} copy {copy}): offsets (dom out, dom down, non out, non down) min "
              f"{np.round(o.min(0), 3).tolist()} median {np.round(np.median(o, 0), 3).tolist()} "
              f"max {np.round(o.max(0), 3).tolist()}")
    print(f"elbow test copies: largest |difference| to the diagnostic's in-memory elbow step {worst:.2e} "
          f"(normalised image units; float16 storage)")
    print(f"paksign_cut (aggregate only): {summ['clips']} clips, median share of frames kept "
          f"{summ['median_kept']:.3f} (min {summ['min_kept']:.3f}), whole-clip fallbacks {summ['whole_fallbacks']}")
    print(f"aug_arm files written: {len(ac.data_files_used())}; training clips per run: "
          + ", ".join(f"{a} {len(ac.expected_train(a))}" for a in ac.ARMS))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        sys.exit(1 if check() else 0)
    if sys.argv[1:]:
        raise SystemExit("usage: arm_make_sets.py [--check]   (without --check it REWRITES every aug_arm file and list)")
    main()
