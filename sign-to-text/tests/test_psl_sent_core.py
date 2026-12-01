"""Stage-A sentence code, numpy only (PSL_SENTENCE_PLAN.md v2 section 9): geometry, missing rule, time,
cutting, joining, bottom crop, leak guards, CTC collapse, strict / lenient WER, reference lines, decision rules."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rumooz_ml.psl_sent import schema as S  # noqa: E402
from rumooz_ml.psl_sent.compose import (AUG, TrainComposer, aug_bottom_crop, aug_hand_swap, aug_mirror,  # noqa: E402
                                        aug_shoulder_collapse, aug_speed, between_frames, compose,
                                        compose_test_sentence, contained_runs, cut_for_position, join_smooth,
                                        load_sentences, n_between, pretrain_mask)
from rumooz_ml.psl_sent.ctc import collapse, ids_to_glosses  # noqa: E402
from rumooz_ml.psl_sent.features import (FEAT_DIM, HAND_FEATURE_COLS, LHAND, RHAND, PointSeq, found_mask,  # noqa: E402
                                         frame_times, prepare_clip, resample, select_points, to_features)
from rumooz_ml.psl_sent.folds import (BanList, BannedSequenceError, FoldGuard, ForbiddenFileError,  # noqa: E402
                                      RealSentence, TrainPool, forbidden_entries, read_hfad_glosses,
                                      read_real_sentences, vocabulary, write_guard_files)
from rumooz_ml.psl_sent.pack import Clip, PointsPack, RawClip, prepare, write_pack  # noqa: E402
from rumooz_ml.psl_sent.scoring import (beats, exact_share, frac, paired_bootstrap, per_clip,  # noqa: E402
                                        reference_lines, seed_check, verdict, wer)
from rumooz_ml.metrics import EditCounts  # noqa: E402


# ------------------------------------------------------------------ synthetic raw clips
def raw_xy75(t=30, sh_y=0.4, wrist_y=0.7, lx=0.6, rx=0.4, hands=True):
    """Shoulders at x = rx / lx (person's right shoulder on the image left), y = sh_y."""
    xy = np.full((t, 75, 2), np.nan, np.float32)
    xy[:, 0] = (0.5, sh_y - 0.15)
    xy[:, 11] = (lx, sh_y)
    xy[:, 12] = (rx, sh_y)
    xy[:, 13] = (lx + 0.05, sh_y + 0.15)
    xy[:, 14] = (rx - 0.05, sh_y + 0.15)
    xy[:, 15] = (lx + 0.02, wrist_y)
    xy[:, 16] = (rx - 0.02, wrist_y)
    if hands:
        k = np.arange(21, dtype=np.float32)[:, None] * 0.004
        xy[:, 33:54] = np.array([lx + 0.02, wrist_y], np.float32) + k
        xy[:, 54:75] = np.array([rx - 0.02, wrist_y], np.float32) - k
    return xy


def raw_clip(key, signer, gloss, t=30, fps=30.0, seg=(5, 20, True), **kw):
    xy = raw_xy75(t, **kw)
    return RawClip(key, signer, gloss, S.clip_relpath(signer, gloss), xy, np.ones((t, 33), np.float32),
                   np.arange(t) * 1000.0 / fps, fps, 1080, 1920, seg[0], seg[1], seg[2])


# ------------------------------------------------------------------ section 4: points, missing, geometry, time
def test_points_used_and_feature_size():
    p = prepare_clip(raw_xy75(), np.ones((30, 33)), None, 25.0, 640, 480)
    assert p.seq.xy.shape[1:] == (49, 2)
    f = to_features(p.seq)
    assert f.shape == (len(p.seq), FEAT_DIM) and FEAT_DIM == 191


def test_geometry_picture_units_centre_and_shoulder_scale():
    # 640 x 480: shoulders 0.2 apart in x = 0.2 * 640/480 picture heights
    p = prepare_clip(raw_xy75(lx=0.6, rx=0.4, sh_y=0.4), np.ones((30, 33)), None, 25.0, 640, 480)
    xy = p.seq.xy
    mid = (xy[:, 1] + xy[:, 2]) / 2
    assert np.allclose(mid, 0, atol=1e-5)
    assert np.allclose(np.linalg.norm(xy[:, 1] - xy[:, 2], axis=-1), 1.0, atol=1e-5)
    # nose 0.15 picture heights above the shoulder line; shoulder width = 0.2 * 4/3 picture heights
    assert np.allclose(xy[:, 0, 1], -0.15 / (0.2 * 640 / 480), atol=1e-4)


def test_hand_relative_copy_is_shape_only():
    p = prepare_clip(raw_xy75(), np.ones((30, 33)), None, 25.0, 640, 480)
    f = to_features(p.seq)
    rel = f[:, 98:140].reshape(-1, 21, 2)
    assert np.allclose(rel[:, 0], 0)                                  # wrist at zero
    assert np.allclose(np.linalg.norm(rel, axis=-1).max(-1), 1.0, atol=1e-5)  # scaled by its own size
    big = to_features(type(p.seq)(p.seq.xy * 3.0, p.seq.found))[:, 98:140]
    assert np.allclose(big, f[:, 98:140], atol=1e-5)                  # independent of arm / body scale


def test_missing_rule_outside_picture_low_visibility_and_nan_hand():
    xy = raw_xy75(t=4)
    xy[0, 15] = (0.5, 1.2)            # left wrist below the picture
    xy[1, 16] = (-0.1, 0.5)           # right wrist left of the picture
    xy[2, 54:75] = np.nan             # right hand not detected
    vis = np.ones((4, 33), np.float32)
    vis[3, 13] = 0.4                  # left elbow low visibility
    f = found_mask(select_points(xy), vis)
    assert not f[0, 5] and f[0, 6]
    assert not f[1, 6]
    assert not f[2, RHAND].any() and f[2, LHAND].all()
    assert not f[3, 3] and f[3, 4]
    p = prepare_clip(xy, vis, np.arange(4) * 40.0, 25.0, 640, 480)
    feats = to_features(p.seq)
    assert feats[0, 182 + 5] == 0 and feats[0, 10] == 0 and feats[0, 11] == 0     # flag and point zeroed
    assert feats[2, 190] == 0 and np.all(feats[2, 56:98] == 0) and np.all(feats[2, 140:182] == 0)
    assert feats[3, 182 + 3] == 0


def test_visibility_skipped_when_file_has_none():
    f = found_mask(select_points(raw_xy75(t=3)), None)
    assert f.all()


def test_time_resampling_to_25fps_flags_nearest_and_no_interpolation_across_missing():
    src_t = np.array([0.0, 1.0, 2.0, 3.0])
    xy = np.zeros((4, 1, 2), np.float32)
    xy[:, 0, 0] = [0.0, 10.0, 20.0, 30.0]
    found = np.array([[True], [True], [False], [True]])
    dst = np.array([0.5, 1.4, 1.6, 2.5, 2.6])
    out, f = resample(xy, found, src_t, dst)
    assert f[:, 0].tolist() == [True, True, False, False, True]
    assert out[0, 0, 0] == pytest.approx(5.0)       # both found: interpolated
    assert out[1, 0, 0] == pytest.approx(10.0)      # partner missing: nearer frame's value, not interpolated
    assert out[4, 0, 0] == pytest.approx(30.0)
    assert out[2, 0, 0] == 0.0 and out[3, 0, 0] == 0.0


def test_time_stamps_used_and_30fps_clip_becomes_25fps():
    t = 31                                   # 1.0 s at 30 fps
    p = prepare_clip(raw_xy75(t=t), np.ones((t, 33)), np.arange(t) * 1000.0 / 30, 30.0, 1080, 1920)
    assert len(p.seq) == 26                  # 0, 40, ..., 1000 ms
    assert np.allclose(frame_times(3, np.array([0.0, 40.0, 80.0]), 99.0), [0, 0.04, 0.08])
    assert np.allclose(frame_times(3, np.array([0.0, np.nan, 80.0]), 25.0), [0, 0.04, 0.08])   # fallback fps


# ------------------------------------------------------------------ cutting and joining
def _clip(t=40, cut=(10, 25), ok=True, wrist_y=0.7, gloss="g", signer="person205"):
    rc = raw_clip("k", signer, gloss, t=t, fps=25.0, seg=(cut[0], cut[1], ok), wrist_y=wrist_y)
    return prepare(rc)


def test_cutting_rule_by_position():
    c = _clip()
    assert (c.cut_start, c.cut_end) == (10, 25)
    assert len(cut_for_position(c, 0, 1)) == 40          # single sign: whole clip
    assert len(cut_for_position(c, 0, 3)) == 26          # first keeps its start: 0..25
    assert len(cut_for_position(c, 1, 3)) == 16          # middle: 10..25
    assert len(cut_for_position(c, 2, 3)) == 30          # last keeps its end: 10..39
    whole = _clip(ok=False)
    assert len(cut_for_position(whole, 1, 3)) == 40      # rule could not decide: whole


def test_cut_points_follow_time_stamps_at_30fps():
    rc = raw_clip("k", "person205", "g", t=61, fps=30.0, seg=(12, 48, True))
    c = prepare(rc)
    assert (c.cut_start, c.cut_end) == (10, 40)          # 0.4 s and 1.6 s at 25 fps


def test_join_in_between_frames_count_and_straight_line():
    a = PointSeq(np.zeros((3, 49, 2), np.float32), np.ones((3, 49), bool))
    b = PointSeq(np.zeros((3, 49, 2), np.float32), np.ones((3, 49), bool))
    assert n_between(a, b) == 2
    b.xy[:, 7:28] += np.array([2.0, 0.0], np.float32)     # left hand travels 2 shoulder widths
    assert n_between(a, b) == 8
    b2 = PointSeq(b.xy.copy(), b.found.copy())
    b2.xy[:, 7:28] = np.array([0.5, 0.0], np.float32)
    assert 2 < n_between(a, b2) < 8
    m = between_frames(a, b, 3)
    assert np.allclose(m.xy[:, 7, 0], [0.5, 1.0, 1.5])
    j = join_smooth([a, b])
    assert len(j) == 3 + 8 + 3


def test_join_hand_missing_at_one_end_stays_missing():
    a = PointSeq(np.zeros((2, 49, 2), np.float32), np.ones((2, 49), bool))
    b = PointSeq(np.ones((2, 49, 2), np.float32), np.ones((2, 49), bool))
    b.found[0, RHAND] = False
    m = between_frames(a, b, 4)
    assert not m.found[:, RHAND].any() and m.found[:, LHAND].all()
    assert np.all(m.xy[:, RHAND] == 0)


def test_speed_changes_length_and_keeps_flags_unaveraged():
    s = PointSeq(np.zeros((41, 49, 2), np.float32), np.ones((41, 49), bool))
    s.found[20:, RHAND] = False
    fast = aug_speed(s, 1.4)
    slow = aug_speed(s, 0.7)
    assert len(fast) < 41 < len(slow)
    assert fast.found.dtype == bool and not fast.found[-1, RHAND].any() and fast.found[0, RHAND].all()


# ------------------------------------------------------------------ augmentations
def test_bottom_crop_hides_points_below_edge():
    s = PointSeq(np.zeros((2, 49, 2), np.float32), np.ones((2, 49), bool))
    s.xy[:, 5] = (0.5, 1.0)       # left wrist (body) 1.0 below the shoulder line
    s.xy[:, 6] = (-0.5, 2.0)      # right wrist 2.0 below
    s.xy[:, 7:28] = (0.5, 1.0)    # left hand at 1.0
    s.xy[:, 28:49] = (-0.5, 2.0)  # right hand at 2.0
    c = aug_bottom_crop(s, 1.5)
    assert c.found[:, 5].all() and not c.found[:, 6].any()
    assert c.found[:, LHAND].all() and not c.found[:, RHAND].any()
    assert np.all(c.xy[:, RHAND] == 0)
    f = to_features(c)
    assert np.all(f[:, 190] == 0) and np.all(f[:, 189] == 1)
    assert AUG.crop_edge == (0.8, 2.5) and AUG.p_crop == 0.5


def test_mirror_and_tracker_faults():
    rng = np.random.default_rng(0)
    s = PointSeq(np.random.default_rng(1).normal(size=(10, 49, 2)).astype(np.float32), np.ones((10, 49), bool))
    s.found[:, RHAND] = False
    s.xy[:, RHAND] = 0
    m = aug_mirror(s)
    assert not m.found[:, LHAND].any() and m.found[:, RHAND].all()
    assert np.allclose(m.xy[:, 1, 0], -s.xy[:, 2, 0])
    assert np.allclose(aug_mirror(m).xy, s.xy)
    c = aug_shoulder_collapse(s, rng, 1, 8)
    changed = np.where(~np.isclose(c.xy[:, 1], s.xy[:, 1]).all(-1))[0]
    assert 1 <= len(changed) <= 8 and np.allclose(c.xy[changed, 1], c.xy[changed, 2])
    w = aug_hand_swap(s, rng, 2, 6)
    sw = np.where(w.found[:, LHAND].all(1) != s.found[:, LHAND].all(1))[0]
    assert 2 <= len(sw) <= 6


def test_pretrain_mask_hides_at_least_30_percent_in_stretches():
    m = pretrain_mask(200, np.random.default_rng(3))
    frames = m.all(axis=1)
    assert 0.3 <= frames.mean() < 0.5
    runs = np.diff(np.r_[0, frames.astype(int), 0])
    lengths = np.where(runs == -1)[0] - np.where(runs == 1)[0]
    assert lengths.min() >= 5                                   # stretches (merged ones can be longer)
    h = pretrain_mask(200, np.random.default_rng(4), frac=0.0)  # hand stretches only
    rows = np.where(h.any(1))[0]
    assert 5 <= len(rows) <= 30 and not h.all(1).any()
    for r in rows:
        cols = set(np.where(h[r])[0])
        assert cols <= set(HAND_FEATURE_COLS[0]) | set(HAND_FEATURE_COLS[1])
        assert cols == set(HAND_FEATURE_COLS[0]) or cols == set(HAND_FEATURE_COLS[1]) or \
            cols == set(HAND_FEATURE_COLS[0]) | set(HAND_FEATURE_COLS[1])


# ------------------------------------------------------------------ leak guards and a tiny fold
SIGNERS = S.SIGNERS
GLOSSES = ["g0", "g1", "g2", "g3", "g4", "s0", "s1"]
REAL = [RealSentence("s0", ["g0", "g1"]), RealSentence("s1", None)]


def make_pack(tmp: Path) -> Path:
    recs = []
    k = 0
    for s in SIGNERS:
        for g in GLOSSES:
            k += 1
            recs.append(raw_clip(S.clip_key(s, g), s, g, t=20 + (k % 7), fps=30.0 if s != "hfad_m1" else 25.0,
                                 seg=(3, 14, k % 4 != 0), wrist_y=0.6 + 0.01 * (k % 5)))
    p = tmp / "pack.npz"
    write_pack(p, recs, {"test": True})
    return p


@pytest.fixture
def fold_env(tmp_path):
    pack = make_pack(tmp_path)
    folds_dir = tmp_path / "folds"
    write_guard_files(folds_dir, GLOSSES, REAL)
    return pack, folds_dir


def test_pack_holds_only_the_49_points(tmp_path):
    rc = raw_clip("person205/pk-hfad-1_g", "person205", "g", t=12)
    rc.xy75[:] = np.where(np.isnan(rc.xy75), 0.5, rc.xy75)          # every one of the 75 points filled
    rc.vis[:] = 0.9
    p = tmp_path / "p.npz"
    write_pack(p, [rc], {})
    with np.load(p, allow_pickle=False) as z:
        xy, vis = z["xy"], z["vis"]
    from rumooz_ml.psl_sent.features import BODY_POSE_IDX, IDX49
    other = np.setdiff1d(np.arange(75), IDX49)
    assert len(other) == 75 - 49
    assert np.isnan(xy[:, other]).all() and np.isfinite(xy[:, IDX49]).all()
    other_vis = np.setdiff1d(np.arange(33), BODY_POSE_IDX)
    assert np.isnan(vis[:, other_vis]).all() and np.isfinite(vis[:, list(BODY_POSE_IDX)]).all()
    p2 = prepare(PointsPack(p).raw("person205/pk-hfad-1_g"))         # features unchanged by the blanking
    rc.xy75 = rc.xy75.astype(np.float16).astype(np.float32)          # (the pack stores float16)
    rc.vis = rc.vis.astype(np.float16).astype(np.float32)
    assert np.array_equal(to_features(p2.seq), to_features(prepare(rc).seq))


def test_inf_is_never_found_and_tiny_shoulder_width_falls_back():
    xy = raw_xy75(t=3)
    xy[0, 54, 0] = np.inf
    xy[1, 0, 1] = -np.inf
    f = found_mask(select_points(xy), None)
    assert not f[0, RHAND].any() and not f[1, 0] and f[2].all()
    flat = raw_xy75(t=3, lx=0.505, rx=0.5)                           # shoulders 0.005 apart: unusable
    p = prepare_clip(flat, None, None, 25.0, 1080, 1920)
    assert p.width_case == "fallback_none" and np.isfinite(p.seq.xy).all()


def test_sentence_file_field_lemmas(tmp_path):
    assert S.SENT_GLOSS_FIELDS[0] == "lemmas"
    sp = tmp_path / "s.jsonl"
    sp.write_text(json.dumps({"lemmas": ["g2", "g3"], "en": "x", "template": "t", "kind": "k"}) + "\n",
                  encoding="utf-8")
    sents, counts = load_sentences(sp, ["g2", "g3"], BanList([["g0", "g1"]]))
    assert sents == [("g2", "g3")] and counts["kept"] == 1


def test_forbidden_list_counts_real_files():
    glosses = read_hfad_glosses()
    real = read_real_sentences()
    for fold in (1, 2, 3):
        rows = forbidden_entries(fold, glosses, real)
        assert len(rows) == 788 + 2 * 13
        assert len({k for k, _ in rows}) == len(rows)
        test = S.FOLD_TEST_SIGNER[fold]
        assert sum(1 for k, _ in rows if k.startswith(test + "/")) == 788
    assert len(vocabulary(glosses, real)) == 775
    assert sum(1 for r in real if r.components) == 10


def test_training_refuses_a_forbidden_file(fold_env):
    pack_path, folds_dir = fold_env
    guard = FoldGuard.from_file(folds_dir / S.f_forbidden(2), 2)
    pack = PointsPack(pack_path, guard=guard)
    with pytest.raises(ForbiddenFileError):
        pack.raw(S.clip_key("person205", "g0"))                 # test person
    with pytest.raises(ForbiddenFileError):
        pack.raw(S.clip_key("person255", "s0"))                 # a training person's real sentence
    with pytest.raises(ForbiddenFileError):
        guard.check(path="/kaggle/input/x/" + S.clip_relpath("person205", "g3"))
    pack.raw(S.clip_key("person255", "g0"))                     # allowed
    pool = TrainPool(pack, guard, 2, ["g0", "g1", "g2", "g3", "g4"])
    assert set(pool.signers) == {"hfad_m1", "person255"}
    with pytest.raises(ForbiddenFileError):
        pool.get("g0", "person205")
    with pytest.raises(ForbiddenFileError):                     # a real sentence slipped into the vocabulary
        TrainPool(pack, guard, 2, ["g0", "s0"])
    with pytest.raises(ValueError):
        TrainPool(PointsPack(pack_path), guard, 2, ["g0"])       # unguarded pack not accepted


def test_banned_sequence_is_never_emitted(fold_env, tmp_path):
    pack_path, folds_dir = fold_env
    guard = FoldGuard.from_file(folds_dir / S.f_forbidden(1), 1)
    ban = BanList.from_file(folds_dir / S.F_BANNED)
    with pytest.raises(BannedSequenceError):
        ban.check(["g0", "g1"])
    pool = TrainPool(PointsPack(pack_path, guard=guard), guard, 1, ["g0", "g1"])
    comp = TrainComposer("R", pool, ban, None, 600, 0)           # 2 signs only: random order can hit g0 g1
    seen = {tuple(comp.example(i)[1]) for i in range(300)}
    assert ("g0", "g1") not in seen and ("g1", "g0") in seen
    with pytest.raises(BannedSequenceError):
        TrainComposer("S", pool, ban, [("g0", "g1")], 600, 0)
    sp = tmp_path / "sent.jsonl"
    sp.write_text("\n".join(json.dumps(x) for x in [
        {"glosses": ["g2", "g3"], "en": "a"}, {"glosses": ["g0", "g1"]}, {"glosses": "g4 g0"},
        {"glosses": ["g9"]}, {"glosses": ["g0"] * 9}]), encoding="utf-8")
    sents, counts = load_sentences(sp, ["g0", "g1", "g2", "g3", "g4"], ban)
    assert sents == [("g2", "g3"), ("g4", "g0")]
    assert counts["banned"] == 1 and counts["no_sign"] == 1 and counts["bad_length"] == 1
    assert counts["no_sign_words"] == {"g9": 1}
    assert contained_runs([("g4", "g0", "g1"), ("g0", "g2", "g1")], ["g0", "g1"]) == 1


def test_composing_is_deterministic_for_a_seed(fold_env):
    pack_path, folds_dir = fold_env
    guard = FoldGuard.from_file(folds_dir / S.f_forbidden(1), 1)
    ban = BanList.from_file(folds_dir / S.F_BANNED)
    vocab = ["g0", "g1", "g2", "g3", "g4"]
    pool = TrainPool(PointsPack(pack_path, guard=guard), guard, 1, vocab)
    sents = [("g2", "g3", "g4"), ("g1", "g0")]
    for arm in ("W", "R", "S", "SM"):
        a = TrainComposer(arm, pool, ban, sents, 600, 7)
        b = TrainComposer(arm, pool, ban, sents, 600, 7)
        for i in (0, 5, 11):
            fa, ga = a.example(i)
            fb, gb = b.example(i)
            assert ga == gb and np.array_equal(fa, fb)
        assert any(not np.array_equal(a.example(0)[0], TrainComposer(arm, pool, ban, sents, 600, 8).example(0)[0])
                   for _ in range(1))
    w = TrainComposer("W", pool, ban, None, 600, 0)
    assert all(len(w.example(i)[1]) == 1 for i in range(20))
    r = TrainComposer("R", pool, ban, None, 600, 0)
    assert all(1 <= len(r.example(i)[1]) <= 5 for i in range(20))     # 1..6, at most 5 distinct signs here


def test_example_mix_of_arm_s(fold_env):
    pack_path, folds_dir = fold_env
    guard = FoldGuard.from_file(folds_dir / S.f_forbidden(3), 3)
    ban = BanList.from_file(folds_dir / S.F_BANNED)
    pool = TrainPool(PointsPack(pack_path, guard=guard), guard, 3, ["g0", "g1", "g2", "g3", "g4"])
    sent = ("g4", "g3", "g2", "g1", "g0", "g4", "g3", "g2")                    # 8 signs, recognisable
    comp = TrainComposer("S", pool, ban, [sent], 10_000, 1)
    n = 500
    got = [tuple(comp.example(i)[1]) for i in range(n)]
    share_written = sum(g == sent for g in got) / n
    assert 0.5 < share_written < 0.7                                         # 3 in 5
    singles = sum(len(g) == 1 for g in got) / n
    assert 0.15 < singles < 0.35                                             # 1 in 5 (+ random of length 1)


def test_test_sentence_composition_has_no_augmentation(fold_env):
    pack_path, _ = fold_env
    pack = PointsPack(pack_path)
    clips = [prepare(pack.raw(S.clip_key("person205", g))) for g in ("g0", "g2", "g3")]
    f1 = compose_test_sentence(clips)
    f2 = compose_test_sentence(clips)
    assert np.array_equal(f1, f2)
    seq = compose(clips, "cut_smooth", None)
    parts = [cut_for_position(c, k, 3) for k, c in enumerate(clips)]
    assert len(seq) >= sum(len(p) for p in parts) + 2 * 2


# ------------------------------------------------------------------ CTC decoding
def test_ctc_greedy_collapses_repeats_and_blanks():
    assert collapse([0, 3, 3, 0, 3, 5, 5, 0, 0]) == [3, 3, 5]
    assert collapse([0, 0, 0]) == []
    assert collapse([2, 2, 2]) == [2]
    assert ids_to_glosses([1, 3], ["a", "b", "c"]) == ["a", "c"]


# ------------------------------------------------------------------ scoring
def test_strict_and_lenient_wer_on_known_examples():
    fam = {"aaia(came)": "come", "aaei(came)": "come", "aao": "come"}
    refs = [["that", "aaia(came)"], ["tm", "aao"]]
    hyps = [["that", "aaei(came)"], ["tm"]]
    s = wer(refs, hyps)
    assert (s.sub, s.dele, s.ins, s.ref_len) == (1, 1, 0, 4)
    l = wer(refs, hyps, fam)
    assert (l.sub, l.dele, l.ins) == (0, 1, 0)
    assert exact_share([["a"], ["aao"]], [["a"], ["aaia(came)"]]) == (1, 2)
    assert exact_share([["a"], ["aao"]], [["a"], ["aaia(came)"]], fam) == (2, 2)
    assert [c.errors for c in per_clip(refs, hyps)] == [1, 1]


def test_reference_lines_on_the_real_sentence_list():
    real = read_real_sentences()
    refs = [r.components for r in real if r.components]
    assert len(refs) == 10 and sum(len(r) for r in refs) == 26
    rl = reference_lines(refs)
    vals = {k: round(100 * v.wer, 1) for k, v in rl.items()}
    assert vals == {"always 'that aaia(came)'": 80.8, "always 'that'": 84.6, "silent": 100.0}


def test_paired_bootstrap_and_beats_rule():
    folds = {1: EditCounts(0, 5, 0, 26), 2: EditCounts(0, 5, 0, 26), 3: EditCounts(0, 5, 0, 26)}
    worse = {1: EditCounts(0, 20, 0, 26), 2: EditCounts(0, 20, 0, 26), 3: EditCounts(0, 20, 0, 26)}
    clips_x = [EditCounts(0, 1 if i % 2 else 0, 0, 3) for i in range(30)]
    clips_y = [EditCounts(0, 3, 0, 3) for _ in range(30)]
    r = beats(folds, worse, clips_x, clips_y, n_boot=2000)
    assert r["beats"] and r["lower_in_all_folds"] and r["bootstrap"]["hi"] < 0
    tie = dict(worse)
    tie[2] = folds[2]
    r2 = beats(folds, tie, clips_x, clips_y, n_boot=2000)
    assert not r2["beats"] and not r2["lower_in_all_folds"]          # a tie is not lower
    small = [EditCounts(0, 1 if i % 2 else 0, 0, 3) for i in range(30)]
    small[0] = EditCounts(0, 2, 0, 3)
    r3 = beats(folds, worse, clips_x, small, n_boot=2000)
    assert not r3["beats"] and not r3["pooled_diff_at_least_10"]
    b = paired_bootstrap([1, 0] * 15, [1, 0] * 15, [2] * 30, n_boot=500)
    assert b["lo"] == b["hi"] == 0.0
    assert verdict("S", "W", r, True) == "S beats W"
    assert verdict("S", "W", r, False).startswith("cannot tell")
    assert verdict("S", "W", r2, True).startswith("cannot tell with 30 clips")


def _load_script(name):
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(f"psl_{name}", root / "scripts" / "psl_sent" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scorer_reads_outputs_only_and_applies_the_rules(tmp_path):
    """Synthetic run folders: S and SM say every real sentence right, W says nothing, R gets fold 1 right only."""
    mtl = _load_script("make_test_lists")
    real = read_real_sentences()
    vocab = vocabulary(read_hfad_glosses(), real)
    runs = tmp_path / "runs"
    for arm, fold, seed in [(x, f, 0) for x in ("W", "R", "S", "SM") for f in (1, 2, 3)] + [("S", 1, 1)]:
        t = mtl.test_lists(fold, vocab, real)
        d = runs / f"{arm}_fold{fold}_seed{seed}"
        d.mkdir(parents=True)
        (d / "settings.json").write_text(json.dumps({"arm": arm, "fold": fold, "seed": seed}), encoding="utf-8")
        (d / "inputs.json").write_text(json.dumps({"points": {"sha256": "x"}, "code": {}}), encoding="utf-8")
        rows = []
        for test in ("test1", "test1_unscored", "test4", "test3"):
            for it in t[test]:
                good = arm in ("S", "SM") or (arm == "R" and fold == 1)
                hyp = (it["ref"] or ["that"]) if good else []
                rows.append({"test": test, "id": it["id"], "signer": it["signer"], "ref": it["ref"], "hyp": hyp})
        (d / "decoded.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        (d / "done.json").write_text("{}", encoding="utf-8")
    sr = _load_script("score_runs")
    assert sr.main(["--runs", str(runs), "--boot", "500"]) == 0
    res = json.loads((runs / "results.json").read_text(encoding="utf-8"))
    assert res["runs_missing"] == []
    assert res["seed_check"]["strict"]["passed"]
    c = res["comparisons"]
    assert c["S>W"]["strict"]["verdict"] == "S beats W"
    assert c["SM>S"]["strict"]["verdict"].startswith("cannot tell with 30 clips")      # tie
    assert not c["S>R"]["strict"]["lower_in_all_folds"]                              # tie on fold 1
    t1 = res["wer_tables"]["test1"]["strict"]
    assert t1["S"]["pooled"]["ref_len"] == 78 and t1["S"]["pooled"]["errors"] == 0
    assert t1["W"]["pooled"]["del"] == 78
    ref = t1["_reference_lines"]["pooled"]
    assert round(100 * ref["always 'that aaia(came)'"]["wer"], 1) == 80.8
    assert res["test3"]["S"]["pooled"]["right"] == 3 * 775
    md = (runs / "RESULTS.md").read_text(encoding="utf-8")
    assert "different framing" in md and "S beats W" in md


# ------------------------------------------------------------------ stage A2 (Addendum 4)
DIGESTS = Path(__file__).resolve().parent / "psl_sent_stageA_digests.json"
REAL_PACK = Path(__file__).resolve().parents[1] / "kaggle_upload/psl_sent/dataset/psl_sent_points_v1.npz"
REAL_SENTS = Path(__file__).resolve().parents[1] / "kaggle_upload/psl_sent/dataset/psl_sentences_hfad_v0.jsonl"


def _dig(feats, glosses, mask=None):
    import hashlib
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(feats, dtype=np.float32).tobytes())
    h.update(json.dumps(list(glosses)).encode())
    if mask is not None:
        h.update(np.packbits(mask).tobytes())
    return h.hexdigest()


def _digests(pool, ban, sents, seeds, n=20):
    out = {}
    for arm in ("W", "R", "S", "SM"):
        for seed in seeds:
            c = TrainComposer(arm, pool, ban, sents if arm in ("S", "SM") else None, 600, seed)
            for ph in ((0, 1) if arm == "SM" else (0,)):
                lst = []
                for i in range(n):
                    f, g = c.example(i, ph)
                    m = pretrain_mask(len(f), np.random.default_rng([seed, ph, i, 7])) if ph == 1 else None
                    lst.append(_dig(f, g, m))
                out[f"{arm}_seed{seed}_phase{ph}"] = lst
    return out


def test_stage_a_arms_unchanged_synthetic(tmp_path):
    """REGRESSION: W, R, S, SM compose exactly what the frozen stage-A code composed (digests recorded before
    the stage-A2 edit, from compose.py 40097bfe...)."""
    ref = json.loads(DIGESTS.read_text(encoding="utf-8"))
    pack = make_pack(tmp_path)
    write_guard_files(tmp_path / "folds", GLOSSES, REAL)
    guard = FoldGuard.from_file(tmp_path / "folds" / S.f_forbidden(1), 1)
    ban = BanList.from_file(tmp_path / "folds" / S.F_BANNED)
    pool = TrainPool(PointsPack(pack, guard=guard), guard, 1, ["g0", "g1", "g2", "g3", "g4"])
    sents = [("g2", "g3", "g4"), ("g1", "g0"), ("g4", "g2", "g3", "g1", "g0")]
    assert _digests(pool, ban, sents, (0, 3)) == ref["synthetic"]
    tp = PointsPack(pack)
    clips = [prepare(tp.raw(S.clip_key("hfad_m1", g))) for g in ("g0", "g2", "g3")]
    assert _dig(compose_test_sentence(clips), ["g0", "g2", "g3"]) == ref["synthetic_test2"]


@pytest.mark.skipif(not (REAL_PACK.exists() and REAL_SENTS.exists()), reason="real pack not on this machine")
def test_stage_a_arms_unchanged_real_pack():
    import hashlib
    ref = json.loads(DIGESTS.read_text(encoding="utf-8"))
    assert hashlib.sha256(REAL_PACK.read_bytes()).hexdigest() == ref["real_pack_sha256"]
    folds = Path(__file__).resolve().parents[1] / S.FOLDS_DIR
    from rumooz_ml.psl_sent.folds import load_vocab
    vocab = load_vocab(folds)
    guard = FoldGuard.from_file(folds / S.f_forbidden(1), 1)
    ban = BanList.from_file(folds / S.F_BANNED)
    pool = TrainPool(PointsPack(REAL_PACK, guard=guard), guard, 1, vocab)
    sents, _ = load_sentences(REAL_SENTS, vocab, ban)
    assert _digests(pool, ban, sents, (0,)) == ref["real_fold1"]
    tp = PointsPack(REAL_PACK)
    keys = [json.loads(x)["keys"] for x in open(folds / S.f_test2(1), encoding="utf-8")][:5]
    assert [_dig(compose_test_sentence([prepare(tp.raw(k)) for k in ks]), ks) for ks in keys] == \
        ref["real_fold1_test2_first5"]


from rumooz_ml.psl_sent.compose import cut_tight_for_position  # noqa: E402
from rumooz_ml.psl_sent.tight import tight_cut, tight_cut_raw, tight_cuts_for_pool  # noqa: E402

RIGHT_UP = {10: 0.68, 11: 0.56, 12: 0.44, 13: 0.32, **{f: 0.3 for f in range(14, 25)},
            25: 0.32, 26: 0.44, 27: 0.56, 28: 0.68}                 # rest 0.8; up (y <= 0.5) = frames 12..26


def rising_xy(t=40, left=None, right=RIGHT_UP, rest_r=0.8, rest_l=0.7):
    """Pose wrists: right rises and falls (RIGHT_UP), left as given ({frame: y}) else at rest."""
    xy = raw_xy75(t=t, wrist_y=rest_r)
    xy[:, 15, 1] = rest_l
    for f, y in (right or {}).items():
        xy[f, 16, 1] = y
    for f, y in (left or {}).items():
        xy[f, 15, 1] = y
    return xy


def _tc(xy, a=5, b=34, ok=True):
    return tight_cut(xy, np.ones((len(xy), 33), np.float32), 1080, 1920, a, b, ok)


def test_tight_cut_rise_plateau_fall():
    tc = _tc(rising_xy())
    assert (tc.start, tc.end, tc.fallback, tc.hands) == (12, 26, False, (1,))
    assert tc.rises[1] > 0 and tc.rises[0] == pytest.approx(0.0)


def test_tight_cut_both_hands_earlier_start_later_end():
    both = rising_xy(left={f: 0.42 for f in range(9, 21)})            # rise 0.28 >= half of 0.5
    tc = _tc(both)
    assert (tc.start, tc.end, tc.hands) == (9, 26, (0, 1))
    weak = rising_xy(left={f: 0.6 for f in range(9, 21)})             # rise 0.1 < half: not counted
    assert (_tc(weak).start, _tc(weak).end, _tc(weak).hands) == (12, 26, (1,))


def test_tight_cut_fallbacks_and_clamping():
    flat = rising_xy(right={})
    tc = _tc(flat)
    assert tc.fallback and tc.reason == "no_rise" and (tc.start, tc.end) == (5, 34)
    tc = _tc(rising_xy(), a=14, b=24)                                 # clamped inside the existing cut
    assert (tc.start, tc.end, tc.fallback) == (14, 24, False)
    tc = _tc(rising_xy(), a=14, b=16)                                 # 3 frames: too short
    assert tc.fallback and tc.reason == "too_short" and (tc.start, tc.end) == (14, 16)
    tc = _tc(rising_xy(), ok=False)
    assert tc.fallback and tc.reason == "segment_not_ok"


def test_tight_cut_missing_wrist_counts_as_rest():
    xy = rising_xy()
    out = [f for f in range(40) if f not in RIGHT_UP]
    xy[out, 16, 1] = 1.3                                               # resting wrist below the picture
    tc = _tc(xy)
    # decision of 1 Dec: such a frame is placed at the bottom edge (y = 1): rest = the bottom edge, rise grows,
    # the threshold is y <= 1 - 0.6 * 0.7 = 0.58, so frames 11..27 are up; the filled frames are never up
    assert (tc.start, tc.end, tc.fallback) == (11, 27, False)
    low_vis = rising_xy()
    vis = np.ones((40, 33), np.float32)
    vis[out, 16] = 0.2                                                 # visibility < 0.5: also the bottom edge
    tc = tight_cut(low_vis, vis, 1080, 1920, 5, 34, True)
    assert (tc.start, tc.end) == (11, 27)
    nan = rising_xy()
    nan[out, 16] = np.nan                                              # not detected at all: no height
    tc = _tc(nan)
    # no height outside the cut -> rest = 10th percentile of the heights it has (higher than the true rest)
    assert (tc.start, tc.end, tc.fallback) == (13, 25, False)
    from rumooz_ml.psl_sent.tight import wrist_heights
    h, has = wrist_heights(xy, np.ones((40, 33), np.float32), 1080, 1920)
    assert has[:, 1].all() and np.allclose(h[out, 1], -(1.0 - 0.4) / (0.2 * 1080 / 1920))


def _rising_clip(gloss="g", signer="person205", t=40, seg=(5, 34, True)):
    rc = RawClip(S.clip_key(signer, gloss), signer, gloss, S.clip_relpath(signer, gloss), rising_xy(t),
                 np.ones((t, 33), np.float32), np.arange(t) * 40.0, 25.0, 1080, 1920, seg[0], seg[1], seg[2])
    return rc, prepare(rc)


def test_tight_first_middle_last_and_single():
    rc, c = _rising_clip()
    tc = tight_cut_raw(rc)
    tight = (c.prepared.to25(tc.start), c.prepared.to25(tc.end))
    assert tight == (12, 26)
    assert len(cut_tight_for_position(c, 0, 3, tight)) == 27           # first: clip start .. tight end
    assert len(cut_tight_for_position(c, 1, 3, tight)) == 15           # middle: 12..26
    assert len(cut_tight_for_position(c, 2, 3, tight)) == 28           # last: 12 .. clip end (39)
    assert len(cut_tight_for_position(c, 0, 1, tight)) == 40           # single sign: whole, as in stage A
    assert len(cut_tight_for_position(c, 1, 3, None)) == len(cut_for_position(c, 1, 3))   # fallback
    rc0, c0 = _rising_clip(seg=(5, 34, False))
    assert len(cut_tight_for_position(c0, 1, 3, tight)) == 40          # cut rule could not decide: whole


def _rising_pool(tmp_path):
    recs = []
    for k, s in enumerate(S.SIGNERS):
        for j, g in enumerate(GLOSSES):
            xy = rising_xy(40 + j)
            recs.append(RawClip(S.clip_key(s, g), s, g, S.clip_relpath(s, g), xy, np.ones((40 + j, 33), np.float32),
                                np.arange(40 + j) * (1000 / 30 if s != "hfad_m1" else 40.0),
                                30.0 if s != "hfad_m1" else 25.0, 1080, 1920, 5, 34, True))
    p = tmp_path / "rpack.npz"
    write_pack(p, recs, {})
    write_guard_files(tmp_path / "folds", GLOSSES, REAL)
    guard = FoldGuard.from_file(tmp_path / "folds" / S.f_forbidden(1), 1)
    pack = PointsPack(p, guard=guard)
    pool = TrainPool(pack, guard, 1, ["g0", "g1", "g2", "g3", "g4"])
    return pool, pack, BanList.from_file(tmp_path / "folds" / S.F_BANNED)


def test_s2_composer_single_signs_untouched_and_deterministic(tmp_path):
    pool, pack, ban = _rising_pool(tmp_path)
    tight, stats = tight_cuts_for_pool(pool, pack)
    assert stats["clips"] == 10 and stats["fallback"] == 0 and stats["tight"] == 10
    assert stats["median_tight_frames_own_fps"] == 15.0
    sents = [("g2", "g3", "g4"), ("g1", "g0"), ("g4", "g2", "g3", "g1", "g0")]
    s = TrainComposer("S", pool, ban, sents, 600, 5)
    s2 = TrainComposer("S2", pool, ban, sents, 600, 5, tight=tight)
    s2b = TrainComposer("S2", pool, ban, sents, 600, 5, tight=tight)
    n_single = n_multi_shorter = 0
    for i in range(80):
        f1, g1 = s.example(i)
        f2, g2 = s2.example(i)
        assert g1 == g2                                                 # same sequences and choices
        fb, gb = s2b.example(i)
        assert gb == g2 and np.array_equal(fb, f2)                      # deterministic for a seed
        if len(g1) == 1:
            n_single += 1
            assert np.array_equal(f1, f2)                               # single signs: unchanged
        else:
            n_multi_shorter += len(f2) < len(f1)
    assert n_single > 5 and n_multi_shorter > 20
    with pytest.raises(ValueError):
        TrainComposer("S2", pool, ban, sents, 600, 5)                   # tight cuts are required
    m = TrainComposer("S2M", pool, ban, sents, 600, 5, tight=tight)
    assert np.array_equal(m.example(3, 1)[0], s2.example(3, 1)[0])      # S2M pre-trains on S2's sequences


def _write_runs(root, specs, inputs, good):
    real = read_real_sentences()
    vocab = vocabulary(read_hfad_glosses(), real)
    mtl = _load_script("make_test_lists")
    for arm, fold, seed in specs:
        t = mtl.test_lists(fold, vocab, real)
        d = root / f"{arm}_fold{fold}_seed{seed}"
        d.mkdir(parents=True)
        (d / "settings.json").write_text(json.dumps({"arm": arm, "fold": fold, "seed": seed, "steps": 10}),
                                         encoding="utf-8")
        (d / "inputs.json").write_text(json.dumps(inputs(arm)), encoding="utf-8")
        rows = []
        for test in ("test1", "test1_unscored", "test4", "test3"):
            for it in t[test]:
                hyp = (it["ref"] or ["that"]) if good(arm, fold) else []
                rows.append({"test": test, "id": it["id"], "signer": it["signer"], "ref": it["ref"], "hyp": hyp})
        (d / "decoded.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        (d / "done.json").write_text("{}", encoding="utf-8")


def test_scorer_also_reads_stage_a_next_to_a2(tmp_path):
    a_specs = [(x, f, 0) for x in ("W", "R", "S", "SM") for f in (1, 2, 3)] + [("S", 1, 1)]
    a2_specs = [(x, f, 0) for x in ("S2", "S2M") for f in (1, 2, 3)] + [("S2", 1, 1)]
    def inp(code, extra=None, model="m"):
        return lambda arm: {"points": {"sha256": "p"},
                            "code": {"rumooz_ml/psl_sent/compose.py": code, "rumooz_ml/psl_sent/model.py": model,
                                     **(extra or {})},
                            "fold_files": {"vocab.json": "v"},
                            **({"sentences": {"sha256": "s"}} if arm in ("S", "SM", "S2", "S2M") else {})}
    new = inp("new", {"rumooz_ml/psl_sent/tight.py": "t"})
    _write_runs(tmp_path / "A", a_specs, inp("old"), lambda arm, f: arm == "SM")
    _write_runs(tmp_path / "A2", a2_specs, new, lambda arm, f: arm in ("S2", "S2M"))
    sr = _load_script("score_runs")
    assert sr.main(["--runs", str(tmp_path / "A2"), "--boot", "300"]) == 2       # A2 runs need --also
    assert sr.main(["--runs", str(tmp_path / "A2"), "--also", str(tmp_path / "A"), "--boot", "300"]) == 0
    res = json.loads((tmp_path / "A2" / "results.json").read_text(encoding="utf-8"))
    assert res["stage"] == "A2" and res["runs_missing"] == []
    assert res["seed_check"]["strict"]["passed"]                        # the two S2 seeds
    assert set(res["seed_checks"]) == {"S", "S2"} and res["seed_checks"]["S"]["strict"]["passed"]
    assert res["comparisons"]["S2>S"]["strict"]["verdict"] == "S2 beats S"
    assert res["comparisons"]["S2M>SM"]["strict"]["verdict"].startswith("cannot tell")    # tie
    q = res["stage_a2_questions"]
    assert q["S2"]["test1"]["below_line"] and q["S2M"]["test4"]["below_line"]
    assert res["test1_deletions_pooled"] == {"W": 78, "R": 78, "S": 78, "SM": 0, "S2": 0, "S2M": 0}
    assert res["code_groups"] == {"same_code_stage_A": True, "same_code_stage_A2": True,
                                  "differs_in": ["rumooz_ml/psl_sent/compose.py", "rumooz_ml/psl_sent/tight.py"]}
    md = (tmp_path / "A2" / "RESULTS.md").read_text(encoding="utf-8")
    assert "Seed check (arm S2" in md and "Seed check (arm S," in md and "Does S2 beat S" in md
    assert "W | 78 | 78" in md and "differs between the groups only in: rumooz_ml/psl_sent/compose.py" in md
    # the stage-A gate: S seeds that differ by >= 10 points make stage-A comparisons 'cannot tell', not A2 ones
    p = tmp_path / "A" / "S_fold1_seed1" / "decoded.jsonl"
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    p.write_text("\n".join(json.dumps({**r, "hyp": r["ref"] or []}) for r in rows), encoding="utf-8")
    assert sr.main(["--runs", str(tmp_path / "A2"), "--also", str(tmp_path / "A"), "--boot", "300"]) == 0
    res = json.loads((tmp_path / "A2" / "results.json").read_text(encoding="utf-8"))
    assert not res["seed_checks"]["S"]["strict"]["passed"]
    assert res["comparisons"]["SM>W"]["strict"]["verdict"].startswith("cannot tell (seed check failed)")
    assert res["comparisons"]["S2>S"]["strict"]["verdict"] == "S2 beats S"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    # a code file outside the three allowed ones differs between the groups: refused
    for d in (tmp_path / "A2").iterdir():
        if d.is_dir():
            arm = d.name.split("_")[0]
            (d / "inputs.json").write_text(json.dumps(inp("new", {"rumooz_ml/psl_sent/tight.py": "t"}, "m2")(arm)),
                                           encoding="utf-8")
    assert sr.main(["--runs", str(tmp_path / "A2"), "--also", str(tmp_path / "A"), "--boot", "300"]) == 2
    for d in (tmp_path / "A2").iterdir():
        if d.is_dir():
            (d / "inputs.json").write_text(json.dumps(new(d.name.split("_")[0])), encoding="utf-8")
    # refusals: a different point pack in one group; a non-A2 run in the A2 folder
    p = tmp_path / "A2" / "S2_fold2_seed0" / "inputs.json"
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "points": {"sha256": "other"}}),
                 encoding="utf-8")
    assert sr.main(["--runs", str(tmp_path / "A2"), "--also", str(tmp_path / "A"), "--boot", "300"]) == 2
    p.write_text(json.dumps(new("S2")), encoding="utf-8")
    assert sr.main(["--runs", str(tmp_path / "A2"), "--also", str(tmp_path / "A"), "--boot", "300"]) == 0
    import shutil
    shutil.copytree(tmp_path / "A" / "W_fold1_seed0", tmp_path / "A2" / "W_fold1_seed0")
    assert sr.main(["--runs", str(tmp_path / "A2"), "--also", str(tmp_path / "A"), "--boot", "300"]) == 2


def test_seed_check():
    assert seed_check(EditCounts(0, 10, 0, 26), EditCounts(0, 12, 0, 26))["passed"]
    assert not seed_check(EditCounts(0, 10, 0, 26), EditCounts(0, 13, 0, 26))["passed"]   # 11.5 points
    assert frac(EditCounts(0, 13, 0, 26)) * 100 == 50
