"""Stage L (PSL_SENTENCE_PLAN.md, Addendum 29.4): gap filling, smoothing and difference channels, group masking, "no
variation", the L5 sign sets and label mapping, the vote, the AUC and the rejection share, the scorer, and that every
stage-L run kind still refuses test clips in training. Tiny and synthetic; the real splits file (small JSON) is read
when it exists. The PakSign pack is never loaded."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))

from rumooz_ml.psl_sent.b_data import ForbiddenClipError  # noqa: E402
from rumooz_ml.psl_sent.features import (BODY, F_LABS, F_LFLAG, F_LREL, F_RABS, F_RFLAG, F_RREL, LHAND, RHAND,  # noqa: E402
                                         PointSeq, to_features)
from rumooz_ml.psl_sent.k_data import SPLITS, KComposer, make_splits, read_splits, split_parts  # noqa: E402
from rumooz_ml.psl_sent.l_data import (L2_FEAT_DIM, OTHER, VARIANTS, LComposer, LPipeline, all_runs, auc,  # noqa: E402
                                       check_spec, diff_channels, fill_gaps, l2_features, l5_mapping, l5_sign_sets,
                                       mask_group, pipeline_of, reject_at_keep, run_name, run_seed, smooth3,
                                       training_plan, variation_of, vote)


def seq_of(t=20, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-1, 1, size=(t, 49, 2)).astype(np.float32)
    return PointSeq(xy, np.ones((t, 49), dtype=bool))


def drop(seq, frames, points):
    s = seq.copy()
    for t in frames:
        s.found[t, points] = False
        s.xy[t, points] = 0.0
    return s


# ------------------------------------------------------------------ the point layout used by the groups
def test_point_layout_is_body_left_right():
    assert (BODY.start, BODY.stop) == (0, 7)
    assert (LHAND.start, LHAND.stop) == (7, 28)
    assert (RHAND.start, RHAND.stop) == (28, 49)
    assert (F_LABS.start, F_RABS.start, F_LREL.start, F_RREL.start, F_LFLAG, F_RFLAG) == (14, 56, 98, 140, 189, 190)


# ------------------------------------------------------------------ L3 gap filling
def test_fill_short_gap_linear_and_found():
    s = seq_of()
    s.xy[2, 3] = (0.0, 0.0)
    s.xy[6, 3] = (4.0, -8.0)
    g = drop(s, range(3, 6), [3])                                  # body point 3 missing for 3 frames
    out = fill_gaps(g)
    assert out.found[3:6, 3].all()
    for k, t in enumerate(range(3, 6), start=1):
        assert np.allclose(out.xy[t, 3], (k * 1.0, k * -2.0))       # on the line from frame 2 to frame 6
    assert np.array_equal(out.xy[:, :3], g.xy[:, :3]) and np.array_equal(out.found[:, 4:], g.found[:, 4:])
    five = fill_gaps(drop(s, range(3, 8), [0]))                    # exactly 5 frames: filled
    assert five.found[3:8, 0].all()


def test_fill_long_gap_and_edges_untouched():
    s = seq_of()
    six = drop(s, range(3, 9), [2])                                # 6 frames: too long
    out = fill_gaps(six)
    assert not out.found[3:9, 2].any() and (out.xy[3:9, 2] == 0).all()
    start = drop(s, range(0, 2), [1])                              # at the start: no found frame before
    end = drop(s, range(18, 20), [5])                              # at the end
    o1, o2 = fill_gaps(start), fill_gaps(end)
    assert not o1.found[0:2, 1].any() and not o2.found[18:20, 5].any()
    assert np.array_equal(fill_gaps(s).xy, s.xy)                   # nothing missing: unchanged


def test_fill_a_hand_together():
    s = seq_of()
    g = drop(s, range(10, 13), list(range(7, 28)))                 # left hand missing for 3 frames
    out = fill_gaps(g)
    assert out.found[10:13, 7:28].all()
    w = np.array([1, 2, 3], dtype=np.float32)[:, None, None] / 4.0
    assert np.allclose(out.xy[10:13, 7:28], (1 - w) * s.xy[9, 7:28][None] + w * s.xy[13, 7:28][None], atol=1e-6)
    long = drop(s, range(10, 16), list(range(28, 49)))             # right hand 6 frames: stays missing, all 21
    o = fill_gaps(long)
    assert not o.found[10:16, 28:49].any()
    part = drop(s, range(10, 12), list(range(28, 49)))
    part.found[10, 30] = True                                      # an inconsistent frame (one point of the hand found)
    o = fill_gaps(part)
    assert o.found[10:12, 28:49].all()                             # the hand is filled as one unit


# ------------------------------------------------------------------ L2 smoothing and differences
def test_smoothing_ignores_missing_frames():
    s = seq_of(8)
    g = drop(s, [3], [0])
    g.xy[3, 0] = (1000.0, 1000.0)                                  # garbage at a missing frame must not leak
    out = smooth3(g)
    assert np.array_equal(out.found, g.found)
    assert np.allclose(out.xy[2, 0], (g.xy[1, 0] + g.xy[2, 0]) / 2)
    assert np.allclose(out.xy[4, 0], (g.xy[4, 0] + g.xy[5, 0]) / 2)
    assert np.allclose(out.xy[5, 0], (g.xy[4, 0] + g.xy[5, 0] + g.xy[6, 0]) / 3)
    assert np.allclose(out.xy[0, 0], (g.xy[0, 0] + g.xy[1, 0]) / 2)     # clip start: two frames
    assert (out.xy[3, 0] == 0).all()                               # the missing frame stays missing
    lone = drop(s, [1, 3], [4])
    assert np.allclose(smooth3(lone).xy[2, 4], lone.xy[2, 4])      # alone between two missing frames: itself


def test_difference_channels():
    s = seq_of(6)
    g = drop(s, [2], [1])                                          # body point 1 missing at frame 2
    g = drop(g, [4], list(range(28, 49)))                          # right hand missing at frame 4
    f = to_features(g)
    d = diff_channels(f)
    assert d.shape == (6, 182) and (d[0] == 0).all()
    assert np.allclose(d[1], f[1, :182] - f[0, :182])
    assert (d[2, 2:4] == 0).all() and (d[3, 2:4] == 0).all()        # either frame missing -> 0
    assert np.allclose(d[2, 0:2], f[2, 0:2] - f[1, 0:2])           # the other points still differ
    for cols in (slice(56, 98), slice(140, 182)):
        assert (d[4, cols] == 0).all() and (d[5, cols] == 0).all()
    assert np.allclose(d[4, 14:56], f[4, 14:56] - f[3, 14:56])
    x = l2_features(g)
    assert x.shape == (6, L2_FEAT_DIM) == (6, 373)
    assert np.array_equal(x[:, :191], f) and np.array_equal(x[:, 191:], d)
    assert pipeline_of("L2").in_dim == 373 and pipeline_of("L1").in_dim == 191


# ------------------------------------------------------------------ L4 groups
def test_group_masking():
    s = seq_of(5)
    for g, hidden in (("G1", range(7, 28)), ("G2", range(28, 49)), ("G3", range(0, 7))):
        m = mask_group(s, g)
        hid = np.zeros(49, bool)
        hid[list(hidden)] = True
        assert not m.found[:, hid].any() and (m.xy[:, hid] == 0).all()
        assert m.found[:, ~hid].all() and np.array_equal(m.xy[:, ~hid], s.xy[:, ~hid])
    f1 = to_features(mask_group(s, "G1"))
    assert (f1[:, 14:56] == 0).all() and (f1[:, 98:140] == 0).all() and (f1[:, F_LFLAG] == 0).all()
    assert (f1[:, F_RFLAG] == 1).all() and (f1[:, 182:189] == 1).all()
    f3 = to_features(mask_group(s, "G3"))
    assert (f3[:, 0:14] == 0).all() and (f3[:, 182:189] == 0).all() and (f3[:, [F_LFLAG, F_RFLAG]] == 1).all()
    assert pipeline_of("L4G2").group == "G2" and pipeline_of("L4S200").group is None


# ------------------------------------------------------------------ the composer
def tiny_prepared(key, signer, token, n=40, seed=0, gap=False):
    from rumooz_ml.psl_sent.pack import RawClip, prepare
    rng = np.random.default_rng(seed)
    xy = np.full((n, 75, 2), np.nan, np.float32)
    xy[:, :33] = rng.uniform(0.3, 0.7, size=(n, 33, 2))
    xy[:, 11] = (0.6, 0.4)
    xy[:, 12] = (0.4, 0.4)
    xy[:, 33:75] = rng.uniform(0.3, 0.7, size=(n, 42, 2))
    if gap:
        xy[10:13, 33:54] = np.nan                                  # left hand lost for 3 frames
    raw = RawClip(key, signer, token, "", xy, None, np.arange(n) * 40.0, 25.0, 480, 480, 0, n - 1, False)
    return prepare(raw)


def tiny_clips(tokens=("a", "b", "c"), gap=False):
    return {t: [tiny_prepared(f"P{j}_{t}", f"P{j}", t, seed=j + 3 * i, gap=gap) for j in (1, 2)]
            for i, t in enumerate(tokens)}


def test_no_variation_returns_the_clip_unchanged():
    tokens = ["a", "b", "c"]
    clips = tiny_clips(tokens)
    comp = LComposer(clips, tokens, 600, seed=0, pipeline=pipeline_of("L1"), variation=variation_of("L1"))
    assert variation_of("L1") == "none"
    for i in range(12):
        f, toks, kind, _ = comp.example_counted(i)
        assert kind == "none"
        same = [c for c in clips[toks[0]] if c.seq.xy.shape[0] == len(f) and np.array_equal(f, to_features(c.seq))]
        assert same, "the example is not one of its sign's clips as it is"


def test_lcomposer_with_stage_k_settings_equals_kcomposer():
    tokens = ["a", "b", "c"]
    clips = tiny_clips(tokens)
    k = KComposer(clips, tokens, 600, seed=3)
    lc = LComposer(clips, tokens, 600, seed=3, pipeline=LPipeline(), variation="k")
    for i in range(10):
        a, b = k.example_counted(i), lc.example_counted(i)
        assert a[1:] == b[1:] and np.array_equal(a[0], b[0])


def test_composer_pipelines():
    tokens = ["a", "b", "c"]
    clips = tiny_clips(tokens, gap=True)
    g1 = LComposer(clips, tokens, 600, seed=0, pipeline=pipeline_of("L4G1"))
    kinds = set()
    for i in range(40):                                            # mirrored examples too: the left hand stays hidden
        f, _, kind, _ = g1.example_counted(i)
        kinds.add(kind)
        assert (f[:, F_LFLAG] == 0).all() and (f[:, 14:56] == 0).all() and (f[:, 98:140] == 0).all()
    assert kinds == {"single", "single+strong"}
    l2 = LComposer(clips, tokens, 600, seed=0, pipeline=pipeline_of("L2"))
    assert l2.example_counted(0)[0].shape[1] == 373
    l3 = LComposer(clips, tokens, 600, seed=0, pipeline=pipeline_of("L3"), variation="none")
    for t in tokens:
        for c in l3.clips[t]:
            assert c.seq.found[10:13, 7:28].all()                   # the 3-frame hand gap is filled in training clips
    assert not clips["a"][0].seq.found[10:13, 7:28].any()          # ... and the input clips are not changed


# ------------------------------------------------------------------ L5
def test_l5_sign_sets_and_mapping():
    tokens = [f"s{i}" for i in range(1, 53)]
    sets = l5_sign_sets(tokens)
    assert (len(sets["U"]), len(sets["O"]), len(sets["B"])) == (10, 10, 32)
    assert not set(sets["U"]) & set(sets["O"]) and not set(sets["U"]) & set(sets["B"])
    assert not set(sets["O"]) & set(sets["B"]) and set(sets["U"]) | set(sets["O"]) | set(sets["B"]) == set(tokens)
    assert l5_sign_sets(tokens) == sets                             # fixed
    assert l5_sign_sets(tokens, seed=1) != sets
    for k in "UOB":
        assert sets[k] == sorted(sets[k], key=tokens.index)        # sign order
    outs, mp, grp = l5_mapping("a", tokens, sets)
    assert len(outs) == 42 and set(outs) == set(sets["B"]) | set(sets["O"])
    assert all(mp[t] is None and grp[t] == "unknown" for t in sets["U"])
    assert all(mp[t] == t and grp[t] == "known" for t in sets["B"] + sets["O"])
    outs, mp, grp = l5_mapping("b", tokens, sets)
    assert len(outs) == 33 and outs[-1] == OTHER and outs[:-1] == sets["B"]
    assert all(mp[t] == OTHER and grp[t] == "O" for t in sets["O"])
    assert all(mp[t] is None and grp[t] == "U" for t in sets["U"])
    assert all(mp[t] == t and grp[t] == "B" for t in sets["B"])
    with pytest.raises(ValueError):
        l5_mapping("b", tokens[:-1] + [OTHER], l5_sign_sets(tokens[:-1] + [OTHER]))


@pytest.mark.skipif(not (ROOT / SPLITS).exists(), reason="the real splits file is not built")
def test_l5_on_the_real_splits():
    sp = read_splits(ROOT / SPLITS)
    sets = l5_sign_sets(sp["tokens"])
    assert sets["U"] == ["afraid", "autumn", "brother", "calm", "cold", "complete", "early", "future", "happy", "night"]
    assert sets["O"] == ["appreciate", "ask", "baby", "come", "fail", "knock", "pass", "say", "scissors", "see"]
    for part, n_out in (("L5a", 42), ("L5b", 33)):
        plan = training_plan(part, sp, "R", "0")
        assert len(plan["out_tokens"]) == n_out and len(plan["test_ids"]) == 256
        clips = sp["clips"]
        assert not {clips[k]["token"] for k in plan["train_ids"]} & set(sets["U"])
        assert not set(plan["train_ids"]) & set(plan["test_ids"])
        assert plan["forbidden"] >= set(plan["test_ids"])


# ------------------------------------------------------------------ the vote, AUC, rejection
def test_vote_sum_and_argmax():
    s, j = vote([[-1.0, -2.0, -3.0], [-5.0, -1.0, -0.5], [-0.1, -2.0, -3.0]])
    assert np.allclose(s, [-6.1, -5.0, -6.5]) and j == 1
    assert vote([[-1.0, -1.0], [-2.0, -2.0]])[1] == 0             # a tie goes to the lower index


def test_auc_and_rejection():
    assert auc([3, 2, 1], [0, 2]) == pytest.approx(4.5 / 6)
    assert auc([5, 6], [1, 2]) == 1.0 and auc([1, 2], [5, 6]) == 0.0 and auc([1], [1]) == 0.5
    assert auc([], [1]) is None
    r = reject_at_keep(list(range(1, 21)), [1.5, 2.0, 3.0])
    assert r["threshold"] == 2.0 and r["known_kept"] == pytest.approx(0.95)
    assert r["unknown_rejected"] == pytest.approx(1 / 3)


# ------------------------------------------------------------------ the runs
def test_the_57_runs():
    runs = all_runs()
    assert len(runs) == 57 and len({run_name(*r) for r in runs}) == 57
    count = {}
    for v, arm, proto, fold, steps in runs:
        check_spec(v, arm, proto, fold)
        assert steps == 3000
        count[v[:2]] = count.get(v[:2], 0) + 1
    assert count == {"L1": 10, "L2": 5, "L3": 10, "L4": 30, "L5": 2}
    assert run_seed("L4S100", "S", "P3") == 102 and run_seed("L4G1", "S", "P3") == 2 and run_seed("L5a", "R", "0") == 0
    with pytest.raises(ValueError):
        check_spec("L2", "K1", "S", "P1")                          # the doubled input cannot start from the PSL model
    with pytest.raises(ValueError):
        check_spec("L5a", "K1", "S", "P1")


# ------------------------------------------------------------------ every run kind refuses test clips
def synthetic_splits(n_signs=52, reps=2):
    clips = [{"id": f"{p}_S{s}_V{r}", "signer": p, "sign": s, "repetition": r, "token": f"sign{s}", "n_frames": 12}
             for p in ("P1", "P2", "P3", "P4", "P5") for s in range(1, n_signs + 1) for r in range(1, reps + 1)]
    return make_splits(clips, [f"sign{s}" for s in range(1, n_signs + 1)])


KINDS = [("L1", "S", "P1"), ("L2", "S", "P2"), ("L3", "S", "P3"), ("L4G1", "S", "P4"), ("L4G3", "S", "P5"),
         ("L4S300", "S", "P1"), ("L5a", "R", "0"), ("L5b", "R", "0")]


def test_training_plans_never_hold_a_forbidden_clip():
    sp = synthetic_splits()
    for v, proto, fold in KINDS:
        plan = training_plan(v, sp, proto, fold)
        train, test = split_parts(sp, proto, fold)
        assert set(plan["test_ids"]) == set(test) and not set(plan["train_ids"]) & plan["forbidden"]
        assert set(plan["train_ids"]) <= set(train)
        bad = copy.deepcopy(sp)
        part = bad[proto][fold]
        part["train"].append(part["test"][0])                      # a test clip slipped into the training part
        with pytest.raises(ForbiddenClipError):
            training_plan(v, bad, proto, fold)


def write_tiny_pack(path, sp):
    from rumooz_ml.psl_sent.pack import RawClip, write_pack
    recs = []
    for i, (k, c) in enumerate(sp["clips"].items()):
        n = 12
        rng = np.random.default_rng(i)
        xy = np.full((n, 75, 2), np.nan, np.float32)
        xy[:, :33] = rng.uniform(0.3, 0.7, size=(n, 33, 2))
        xy[:, 11] = (0.6, 0.4)
        xy[:, 12] = (0.4, 0.4)
        xy[:, 33:75] = rng.uniform(0.3, 0.7, size=(n, 42, 2))
        recs.append(RawClip(k, c["signer"], c["token"], f"x/{k}", xy, None, np.arange(n) * 40.0, 25.0, 480, 480, 0,
                            n - 1, False))
    write_pack(path, recs, {"test": True})


def test_every_run_kind_refuses_test_clips_in_training(tmp_path):
    import l_train_run as LT
    sp = synthetic_splits()
    pack = tmp_path / "pack.npz"
    write_tiny_pack(pack, sp)
    for v, proto, fold in KINDS:
        plan = training_plan(v, sp, proto, fold)
        comp, info = LT.load_training(str(pack), sp, plan, pipeline_of(v), variation_of(v), 600, 0)
        f, toks, _, _ = comp.example_counted(0)
        assert toks[0] in plan["out_tokens"] and f.shape[1] == pipeline_of(v).in_dim
        assert info["n_outputs"] == len(plan["out_tokens"])
        t = plan["test_ids"][0]                                    # the guarded pack refuses a test clip
        bad = dict(plan, train_ids=plan["train_ids"] + [t], target=dict(plan["target"], **{t: plan["out_tokens"][0]}))
        with pytest.raises(ForbiddenClipError):
            LT.load_training(str(pack), sp, bad, pipeline_of(v), variation_of(v), 600, 0)
        clips = tiny_clips(("a", "b"))                             # and the composer refuses one by key
        with pytest.raises(ForbiddenClipError):
            LComposer(clips, ["a", "b"], 600, 0, forbidden_keys={"P1_b"}, pipeline=pipeline_of(v),
                      variation=variation_of(v))
    plan = training_plan("L5a", sp, "R", "0")                      # L5: an unknown sign's TRAINING clip is refused too
    u_train = [k for k in split_parts(sp, "R", "0")[0] if sp["clips"][k]["token"] in plan["l5_sets"]["U"]]
    assert u_train and set(u_train) <= plan["forbidden"]
    bad = dict(plan, train_ids=plan["train_ids"] + u_train[:1], target=dict(plan["target"], **{u_train[0]: "sign1"}))
    with pytest.raises(ForbiddenClipError):
        LT.load_training(str(pack), sp, bad, pipeline_of("L5a"), "k", 600, 0)


# ------------------------------------------------------------------ the scorer
def fake_l_run(root, v, arm, proto, fold, rows, tokens, steps=3000):
    d = root / run_name(v, arm, proto, fold, steps)
    d.mkdir(parents=True)
    (d / "settings.json").write_text(json.dumps({"stage": "L", "variant": v, "arm": arm, "protocol": proto,
                                                 "fold": fold, "steps": steps, "tokens": tokens}), encoding="utf-8")
    (d / "decoded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "done.json").write_text("{}", encoding="utf-8")


def test_scorer_readings_votes_and_missing(tmp_path):
    import l_score_runs as LS
    tokens = ["a", "b", "c"]
    runs, base = tmp_path / "runs", tmp_path / "base"
    base.mkdir()
    kres = {"S": {"K0": {"top1": {"mean": 50.0}, "per_signer": {p: {"top1": 50.0} for p in LS.S_FOLDS}},
                  "K1": {"top1": {"mean": 70.0}, "per_signer": {p: {"top1": 70.0} for p in LS.S_FOLDS}}}}
    (tmp_path / "k.json").write_text(json.dumps(kres), encoding="utf-8")

    def rows(n_ok, n=10, scores=None):
        return [{"id": f"c{i}", "ref": "a", "top1": "a" if i < n_ok else "b",
                 "scores": scores[i] if scores else [0.0, -1.0, -2.0], "n_frames": 10} for i in range(n)]

    for p in LS.S_FOLDS:
        fake_l_run(runs, "L1", "K0", "S", p, rows(6), tokens)       # 60 %: +10 -> helps
        fake_l_run(runs, "L3", "K1", "S", p, rows(7), tokens)       # 70 %: 0 -> no difference
    for p in LS.S_FOLDS[:4]:
        fake_l_run(runs, "L2", "K0", "S", p, rows(2), tokens)       # one signer missing -> withheld
    # L4 on every fold: base says b on all clips (wrong); G1+G2+G3 push a on clips 0..7; seeds push a on 0..2
    for p in LS.S_FOLDS:
        brow = [{"id": f"c{i}", "ref": "a", "top1": "b", "scores": [-1.0, 0.0, -5.0], "n_frames": 10} for i in range(10)]
        (base / f"{p}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in brow), encoding="utf-8")
        (base / f"{p}.meta.json").write_text(json.dumps({"tokens": tokens}), encoding="utf-8")
        for v in ("L4G1", "L4G2", "L4G3"):
            sc = [[0.0, -1.0, -5.0] if i < 8 else [-1.0, 0.0, -5.0] for i in range(10)]
            fake_l_run(runs, v, "K0", "S", p, rows(8, scores=sc), tokens)
        for v in ("L4S100", "L4S200", "L4S300"):
            sc = [[0.0, -1.0, -5.0] if i < 3 else [-1.0, 0.0, -5.0] for i in range(10)]
            fake_l_run(runs, v, "K0", "S", p, rows(3, scores=sc), tokens)
    l5 = [{"id": f"k{i}", "ref": "a", "group": "known", "top1": "a" if i < 3 else "b", "top_score": -float(i),
           "n_frames": 10, "scores": []} for i in range(4)]
    l5 += [{"id": f"u{i}", "ref": "z", "group": "unknown", "top1": "a", "top_score": -10.0 - i, "n_frames": 10,
            "scores": []} for i in range(2)]
    fake_l_run(runs, "L5a", "K1", "R", "0", l5, tokens)
    res = LS.score(runs, tmp_path / "k.json", base)
    assert res["L1_L3"]["L1"]["K0"]["mean"] == pytest.approx(60.0)
    assert res["L1_L3"]["L1"]["K0"]["reading"] == "helps"
    assert res["L1_L3"]["L3"]["K1"]["reading"] == "no difference"
    assert res["L1_L3"]["L2"]["K0"]["reading"] is None and "L2_K0_S_P5_3000" in res["missing_runs"]
    assert res["L1_L3"]["L1"]["K1"]["reading"] is None and "L1_K1_S_P1_3000" in res["missing_runs"]
    assert res["L4"]["groups_mean"] == pytest.approx(80.0)          # 3 x (0 vs -1) + base (-1 vs 0) -> a on 0..7
    assert res["L4"]["seeds_mean"] == pytest.approx(30.0)
    assert res["L4"]["base_mean"] == pytest.approx(0.0)
    assert res["L4"]["reading"] == "groups above seeds"
    assert res["L5a"]["known_top1"] == pytest.approx(75.0) and res["L5a"]["auc_top_score"] == 1.0
    assert res["L5a"]["reject_top_score"]["unknown_rejected"] == 1.0
    assert res["L5b"] is None and "L5b_K1_R_seed0_3000" in res["missing_runs"]
    md = LS.markdown(res)
    assert "| L1 | K0 | 60.00 |" in md and "withheld" in md
