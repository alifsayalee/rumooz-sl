"""Tests of scripts/rep12_fix_glitches.py (plan docs/ml/HFAD_REP12_PLAN.md §9a). Synthetic arrays only; files are
written under pytest's tmp_path only. No model, no torch."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import rep12_fix_glitches as fx  # noqa: E402

W, H = 1080, 1920


def clip(T=20, seed=0):
    """(T, 543, 3) float64: every point found; shoulders 0.2 apart in x (216 px); points drift linearly in time."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.7, size=(543, 3))
    lm = base[None] + 0.001 * np.arange(T)[:, None, None]
    lm[:, 11, 0], lm[:, 12, 0] = 0.6, 0.4
    lm[:, 11, 1] = lm[:, 12, 1] = 0.4
    return lm


def collapse(lm, frames):
    """Shoulders almost on one point in these frames (a glitch); body and hand points also jump."""
    for t in frames:
        lm[t, 11, :2] = (0.5, 0.4)
        lm[t, 12, :2] = (0.51, 0.4)
        lm[t, 13:75] += 0.3
    return lm


def test_mask_same_as_glitch_sets():
    import rep12_glitch_sets as gs
    lm = collapse(clip(30), [3, 4, 10])
    lm[7, :33] = np.nan                                            # a frame with no pose
    m1, med1 = fx.glitch_mask(lm, W, H)
    m2, med2 = gs.glitch_mask(lm.astype(np.float64), W, H)
    assert np.array_equal(m1, m2) and med1 == med2
    assert list(np.flatnonzero(m1)) == [3, 4, 10]


def test_no_pose_frames_are_not_glitches():
    lm = clip(10)
    lm[2:5, :33] = np.nan
    m, _ = fx.glitch_mask(lm, W, H)
    assert not m.any()
    lm[:, :33] = np.nan
    m, med = fx.glitch_mask(lm, W, H)
    assert not m.any() and np.isnan(med)


def test_single_frame_run_linear():
    lm0 = clip(20)
    lm = collapse(lm0.copy(), [5])
    m, _ = fx.glitch_mask(lm, W, H)
    out, info = fx.repair(lm, m)
    assert info["repaired_runs"] == 1 and info["repaired_frames"] == 1
    assert np.allclose(out[5, :75], 0.5 * (lm[4, :75] + lm[6, :75]))
    assert np.allclose(out[5, :75], lm0[5, :75])                   # points drift linearly, so the line is exact
    assert np.array_equal(out[:, 75:], lm[:, 75:])                 # face untouched
    keep = np.ones(20, bool)
    keep[5] = False
    assert np.array_equal(out[keep], lm[keep])


def test_multi_frame_run_linear_by_frame_number():
    lm = collapse(clip(20), [6, 7, 8])
    m, _ = fx.glitch_mask(lm, W, H)
    out, info = fx.repair(lm, m)
    assert info["runs"] == 1 and info["repaired_frames"] == 3 and info["longest_run"] == 3
    for t, w in ((6, 0.25), (7, 0.5), (8, 0.75)):
        assert np.allclose(out[t, :75], lm[5, :75] * (1 - w) + lm[9, :75] * w)


def test_point_missing_in_one_neighbour_takes_nearer():
    lm = collapse(clip(20), [6, 7, 8])
    lm[9, 54:75] = np.nan                                          # right hand missing in the frame after
    lm[5, 33:54] = np.nan                                          # left hand missing in the frame before
    m, _ = fx.glitch_mask(lm, W, H)
    out, _ = fx.repair(lm, m)
    # right hand: frames 6 (w .25) -> frame 5 value; 7 (w .5, tie) -> later = missing; 8 (w .75) -> missing
    assert np.array_equal(out[6, 54:75], lm[5, 54:75])
    assert np.isnan(out[7, 54:75]).all() and np.isnan(out[8, 54:75]).all()
    # left hand: 6 -> missing (nearer = frame 5, missing); 7 (tie) -> frame 9; 8 -> frame 9
    assert np.isnan(out[6, 33:54]).all()
    assert np.array_equal(out[7, 33:54], lm[9, 33:54]) and np.array_equal(out[8, 33:54], lm[9, 33:54])
    # pose: both neighbours found -> the line
    assert np.allclose(out[7, :33], 0.5 * (lm[5, :33] + lm[9, :33]))


def test_point_missing_in_both_neighbours_stays_missing():
    lm = collapse(clip(20), [6, 7])
    lm[5, 54:75] = np.nan
    lm[8, 54:75] = np.nan
    m, _ = fx.glitch_mask(lm, W, H)
    out, _ = fx.repair(lm, m)
    assert np.isnan(out[6:8, 54:75]).all()                        # was found (with a jump) in the glitch frames


def test_tie_takes_later_neighbour():
    lm = collapse(clip(20), [10])                                  # one frame: w = 0.5 exactly
    lm[11, 40] = np.nan
    m, _ = fx.glitch_mask(lm, W, H)
    out, _ = fx.repair(lm, m)
    assert np.isnan(out[10, 40]).all()                            # later neighbour (missing) wins the tie
    lm = collapse(clip(20), [10])
    lm[9, 40] = np.nan
    m, _ = fx.glitch_mask(lm, W, H)
    out, _ = fx.repair(lm, m)
    assert np.array_equal(out[10, 40], lm[11, 40])


def test_run_at_start_and_end_copies_its_one_neighbour():
    lm = collapse(clip(20), [0, 1, 2, 18, 19])
    lm[3, 54:75] = np.nan                                          # whatever the neighbour holds is copied, missing too
    m, _ = fx.glitch_mask(lm, W, H)
    out, info = fx.repair(lm, m)
    assert info["repaired_runs"] == 2 and info["repaired_frames"] == 5
    for t in (0, 1, 2):
        assert np.array_equal(out[t, :75], lm[3, :75], equal_nan=True)
    for t in (18, 19):
        assert np.array_equal(out[t, :75], lm[17, :75])
    assert np.array_equal(out[:, 75:], lm[:, 75:])


def test_run_of_16_is_left_alone_15_is_repaired():
    lm = collapse(clip(60), range(10, 26))                         # 16 frames
    m, _ = fx.glitch_mask(lm, W, H)
    out, info = fx.repair(lm, m)
    assert info["long_runs"] == 1 and info["long_run_frames"] == 16 and info["repaired_frames"] == 0
    assert np.array_equal(out, lm)
    lm = collapse(clip(60), range(10, 25))                         # 15 frames
    m, _ = fx.glitch_mask(lm, W, H)
    out, info = fx.repair(lm, m)
    assert info["long_runs"] == 0 and info["repaired_frames"] == 15


def test_whole_file_glitch_cannot_happen_but_is_refused():
    lm = clip(5)
    with pytest.raises(ValueError):
        fx.repair(lm, np.ones(5, bool))


# ------------------------------------------------------------------------------------------------ files

def save(path: Path, lm: np.ndarray, vis=True):
    """As the converter writes (save_clip_v2): lm float16, meta JSON string, vis float16 (T, 33), t_ms float64."""
    T = len(lm)
    meta = {"width": W, "height": H, "fps": 30.0, "n_frames": T, "format_version": 2}
    arrays = {"lm": lm.astype(np.float16), "meta": json.dumps(meta)}
    if vis:
        arrays["vis"] = np.linspace(0, 1, T * 33).reshape(T, 33).astype(np.float16)
    arrays["t_ms"] = np.arange(T) * 33.0
    with open(path, "wb") as f:
        np.savez_compressed(f, **arrays)
    return path


def test_fix_file_no_glitch_is_byte_identical(tmp_path):
    src = save(tmp_path / "a.npz", clip(20))
    (tmp_path / "out").mkdir()
    row = fx.fix_file(src, tmp_path / "out" / "a.npz")
    assert row["action"] == "copied" and row["glitch_frames"] == 0
    assert (tmp_path / "out" / "a.npz").read_bytes() == src.read_bytes()
    assert row["sha256_before"] == row["sha256_after"]


def test_fix_file_rewrites_only_the_run(tmp_path):
    lm = collapse(clip(20), [5, 6])
    src = save(tmp_path / "a.npz", lm)
    (tmp_path / "out").mkdir()
    row = fx.fix_file(src, tmp_path / "out" / "a.npz")
    assert row["action"] == "rewritten" and row["glitch_frames"] == 2 and row["repaired_frames"] == 2
    assert row["glitch_frames_after"] == 0 and row["sha256_before"] != row["sha256_after"]
    with np.load(src) as a, np.load(tmp_path / "out" / "a.npz") as b:
        assert a.files == b.files
        assert b["lm"].dtype == np.float16
        assert np.array_equal(a["vis"], b["vis"]) and np.array_equal(a["t_ms"], b["t_ms"])
        assert str(a["meta"]) == str(b["meta"])
        assert a["lm"][:, 75:].tobytes() == b["lm"][:, 75:].tobytes()
        assert a["lm"][[0, 1, 2, 3, 4, 7, 8]].tobytes() == b["lm"][[0, 1, 2, 3, 4, 7, 8]].tobytes()


def test_fix_signer_folder(tmp_path, monkeypatch):
    src_root, out_root = tmp_path / "hfad_rep", tmp_path / "hfad_rep_fixed"
    d = src_root / "person9_front"
    d.mkdir(parents=True)
    save(d / "pk-hfad-1_a.npz", clip(20))
    save(d / "pk-hfad-1_b.npz", collapse(clip(20, 1), [3]))
    save(d / "pk-hfad-1_c.npz", collapse(clip(40, 2), range(5, 22)))     # a 17-frame run: left alone
    (d / "manifest.csv").write_text("file\na\nb\nc\n", encoding="utf-8")
    monkeypatch.setattr(fx.rc, "REP_ROOT", src_root)
    rows, tot = fx.fix_signer("person9", "front", src_root, out_root, log_every=0)
    assert tot["files"] == 3 and tot["files_copied_byte_identical"] == 2 and tot["files_rewritten"] == 1
    assert tot["glitch_frames"] == 18 and tot["long_run_frames"] == 17 and tot["glitch_frames_left_after_repair"] == 17
    o = out_root / "person9_front"
    assert (o / "manifest.csv").read_bytes() == (d / "manifest.csv").read_bytes()
    assert (o / "pk-hfad-1_c.npz").read_bytes() == (d / "pk-hfad-1_c.npz").read_bytes()
    assert (o / "glitch_manifest.csv").read_text(encoding="utf-8").splitlines()[0].split(",") == fx.MANIFEST_FIELDS
    with pytest.raises(SystemExit):                                     # a second repair needs --force
        fx.fix_signer("person9", "front", src_root, out_root, log_every=0)
    with pytest.raises(SystemExit):                                     # never into the originals
        fx.fix_signer("person9", "front", src_root, src_root, force=True, log_every=0)
    n = fx.n9(rows, {"pk-hfad-1_a.npz", "pk-hfad-1_c.npz"})
    assert n["clips_with_a_long_unrepaired_run"] == 1 and n["glitch_frames"] == 17
    assert n["verdict"] == "FAIL"                                       # 17 / 60 frames > 5%


def test_n9_limits():
    row = lambda f, fr, g, lr: {"file": f, "frames": fr, "glitch_frames": g // 2, "swapped_frames": g - g // 2,  # noqa: E731
                                "bad_frames": g, "long_runs": lr, "bad_frames_after": 0}
    ok = [row(f"x{i}", 100, 5, int(i < 5)) for i in range(10)]          # 5 long-run clips, 5.0 % bad: PASS
    assert fx.n9(ok, {r["file"] for r in ok})["verdict"] == "PASS"
    bad = ok + [row("y", 100, 0, 1)]                                    # 6 clips with a long run
    assert fx.n9(bad, {r["file"] for r in bad})["verdict"] == "FAIL"
    bad = [row(f"x{i}", 100, 6, 0) for i in range(10)]                  # 6 %
    assert fx.n9(bad, {r["file"] for r in bad})["verdict"] == "FAIL"


# ------------------------------------------------------------------------------------------------ swapped frames (v3.1)

def swap(lm, frames):
    """The tracker gives the left shoulder as the right one (full width, other side); hands swap too."""
    for t in frames:
        lm[t, 11, 0], lm[t, 12, 0] = 0.4, 0.6
        lm[t, 33:54], lm[t, 54:75] = lm[t, 54:75].copy(), lm[t, 33:54].copy()
    return lm


def test_swap_mask_same_as_swap_check():
    import rep12_swap_check as sc
    lm = swap(collapse(clip(30), [4, 9]), [5, 6, 7, 8])
    lm[12, :33] = np.nan                                           # no pose: never swapped
    s, usual = fx.swap_mask(lm, W)
    has, g, s2, usual2 = sc.masks(lm.astype(np.float64), W, H)
    assert np.array_equal(s, s2) and usual == usual2 == 1.0
    assert np.array_equal(fx.glitch_mask(lm, W, H)[0], g)
    assert list(np.flatnonzero(s)) == [4, 5, 6, 7, 8, 9]          # collapse frames 0.5 / 0.51 are on the other side


def test_swapped_stretch_between_two_collapse_frames_is_one_run():
    lm0 = clip(30)
    lm = swap(collapse(lm0.copy(), [5, 10]), [6, 7, 8, 9])
    m = fx.bad_masks(lm, W, H)
    assert fx.runs(m["bad"]) == [(5, 10)]
    out, info = fx.repair(lm, m["bad"])
    assert info["repaired_runs"] == 1 and info["repaired_frames"] == 6
    assert np.allclose(out[5:11, :75], lm0[5:11, :75])            # linear drift: the line is exact
    assert not fx.bad_masks(out, W, H)["bad"].any()                # nothing left after the repair


def test_swapped_stretch_alone():
    lm0 = clip(30)
    lm = swap(lm0.copy(), [12, 13, 14])
    m = fx.bad_masks(lm, W, H)
    assert not m["glitch"].any() and list(np.flatnonzero(m["swapped"])) == [12, 13, 14]
    out, info = fx.repair(lm, m["bad"])
    assert info["repaired_frames"] == 3 and np.allclose(out[12:15, :75], lm0[12:15, :75])
    assert not fx.bad_masks(out, W, H)["bad"].any()


def test_neighbours_always_have_the_usual_side():
    rng = np.random.default_rng(3)
    lm = clip(200)
    for t in rng.choice(200, 30, replace=False):
        (collapse if rng.random() < 0.5 else swap)(lm, [int(t)])
    m = fx.bad_masks(lm, W, H)
    side = np.sign(lm[:, 11, 0] - lm[:, 12, 0])
    for a, b in fx.runs(m["bad"]):
        for t in (a - 1, b + 1):
            if 0 <= t < len(lm):
                assert side[t] == m["usual"] and not m["glitch"][t]
    out, _ = fx.repair(lm, m["bad"])
    assert not fx.bad_masks(out, W, H)["bad"].any()


def test_file_whose_usual_side_is_the_other_one():
    lm = swap(clip(30), range(30))                                 # every frame: left shoulder on the picture's left
    lm[[7, 8], 11, 0], lm[[7, 8], 12, 0] = 0.6, 0.4                # two frames the other way: these are swapped
    s, usual = fx.swap_mask(lm, W)
    assert usual == -1.0 and list(np.flatnonzero(s)) == [7, 8]
    m = fx.bad_masks(lm, W, H)
    out, info = fx.repair(lm, m["bad"])
    assert info["repaired_frames"] == 2 and not fx.bad_masks(out, W, H)["bad"].any()


def test_mixed_run_of_16_is_left_alone():
    lm = swap(collapse(clip(60), range(10, 18)), range(18, 26))    # 8 collapse + 8 swapped frames = one run of 16
    m = fx.bad_masks(lm, W, H)
    assert fx.runs(m["bad"]) == [(10, 25)]
    out, info = fx.repair(lm, m["bad"])
    assert info["long_runs"] == 1 and info["long_run_frames"] == 16 and np.array_equal(out, lm)


def test_fix_file_reports_glitch_swapped_bad_and_left(tmp_path):
    lm = swap(collapse(clip(60), [5, 9]), [6, 7, 8])
    lm = swap(collapse(lm, range(30, 38)), range(38, 46))          # a 16-frame mixed run: left as it is
    src = save(tmp_path / "a.npz", lm)
    (tmp_path / "out").mkdir()
    r = fx.fix_file(src, tmp_path / "out" / "a.npz")
    assert (r["glitch_frames"], r["swapped_frames"], r["bad_frames"], r["bad_runs"]) == (10, 21, 21, 2)
    assert r["repaired_frames"] == 5 and r["long_run_frames"] == 16 and r["bad_frames_after"] == 16
    assert r["usual_side"] == 1
    t = fx.totals([r])
    assert t["files_with_bad_frames_left"] == {"a.npz": {"glitch": 8, "swapped": 16, "in_long_runs": 16}}


def test_out_root_guard():
    with pytest.raises(SystemExit):
        fx.check_out_root(fx.rc.REP_ROOT / "x", fx.rc.REP_ROOT)
    with pytest.raises(SystemExit):
        fx.check_out_root(ROOT / "results" / "analysis_hfad_rep" / "x", fx.rc.REP_ROOT)
    fx.check_out_root(fx.FIXED_ROOT, fx.rc.REP_ROOT)
