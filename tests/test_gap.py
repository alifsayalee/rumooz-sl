"""Phone-gap diagnostic (docs/ml/PHONE_GAP_PLAN.md): unit tests on SYNTHETIC data only. No model, no test clip."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gap_common as gc  # noqa: E402
import gap_stats as gs  # noqa: E402
import gap_transforms as gt  # noqa: E402


# ----------------------------------------------------------------------------------------------- synthetic clips

def make_clip(T: int = 120, fps: float = 30.0, width: int = 640, height: int = 480, seed: int = 0,
              rest_in: int = 20, rest_out: int = 20, right_handed: bool = True) -> dict:
    """A body in the middle of the frame: shoulders 0.3 of the height apart, elbows below, wrists below the elbows at
    rest and raised (right / dominant wrist above its elbow, moving) in the middle frames; both hands found."""
    rng = np.random.default_rng(seed)
    xy = np.full((T, 75, 2), np.nan)
    cx, cy, sw = width / 2, height * 0.45, height * 0.3
    pose = np.zeros((33, 2))
    pose[:, 0], pose[:, 1] = cx, cy - 0.5 * sw                       # head-ish default for every pose point
    pose[11], pose[12] = (cx + sw / 2, cy), (cx - sw / 2, cy)        # signer's left shoulder on image right
    pose[13], pose[14] = (cx + 0.6 * sw, cy + 0.8 * sw), (cx - 0.6 * sw, cy + 0.8 * sw)
    pose[23:33, 1] = cy + 2 * sw
    for t in range(T):
        p = pose.copy()
        active = rest_in <= t < T - rest_out
        lw = np.array([cx + 0.6 * sw, cy + 1.6 * sw])
        rw = np.array([cx - 0.6 * sw, cy + 1.6 * sw])
        sign = rw if right_handed else lw
        if active:
            ph = (t - rest_in) / max(1, T - rest_in - rest_out)
            sign[:] = [cx - 0.3 * sw + 0.4 * sw * np.sin(6 * ph), cy - 0.2 * sw + 0.3 * sw * np.cos(4 * ph)]
        p[15], p[16] = lw, rw
        xy[t, :33] = p
        for sl, w in ((gt.LH, lw), (gt.RH, rw)):
            xy[t, sl] = w + rng.normal(0, 0.05 * sw, (21, 2)) + np.linspace(0, 0.2 * sw, 21)[:, None]
    xy[..., 0] /= width
    xy[..., 1] /= height
    return {"xy": xy, "t": np.arange(T) / fps, "width": width, "height": height, "fps": fps}


def same(a: dict, b: dict) -> bool:
    return (a["xy"].shape == b["xy"].shape and np.array_equal(np.isnan(a["xy"]), np.isnan(b["xy"]))
            and np.allclose(np.nan_to_num(a["xy"]), np.nan_to_num(b["xy"])) and np.allclose(a["t"], b["t"])
            and (a["width"], a["height"], a["fps"]) == (b["width"], b["height"], b["fps"]))


TARGETS = {"dom": {"active": 0.35, "rest": 0.25}, "non": {"active": 0.6, "rest": 0.3}}
RUNS = {"dom": np.array([0.033, 0.067, 0.1, 0.2]), "non": np.array([0.033, 0.3])}


# ----------------------------------------------------------------------------------------------- helpers / identity

def test_synthetic_clip_is_sane():
    c = make_clip()
    assert gt.dominant(c) == "right"
    assert gt.dominant(make_clip(right_handed=False)) == "left"
    assert gt.raised(c, "right").sum() == 80 and not gt.raised(c, "left").any()
    assert gt.lead_in_out_s(c) == pytest.approx((20 / 30, 20 / 30))
    assert gt.shoulder_width_px(c) == pytest.approx(0.3 * 480)


def test_identity_returns_an_equal_copy():
    c = make_clip()
    d = gt.identity(c)
    assert same(c, d) and d["xy"] is not c["xy"]


def test_every_transform_leaves_its_input_unchanged():
    c = make_clip()
    keep = gt.copy_clip(c)
    rng = np.random.default_rng(0)
    gt.drop_hands(c, TARGETS, RUNS, rng)
    gt.jitter(c, 0.1, 0.1, 0.1, rng=rng)
    gt.capture_rate(c, 25.0)
    gt.add_rest(c, 2.0, 2.0, gt.rest_template([c]))
    gt.reframe(c, 0.2, (0.5, 0.5))
    gt.shift_elbows(c, (0.1, -0.2), (0.1, -0.2))
    gt.fill_gaps(c, 0.3)
    gt.smooth(c, 0.05)
    assert same(c, keep)


# ----------------------------------------------------------------------------------------------- (a) hands

def test_drop_hands_hits_each_target_share_exactly():
    c = make_clip()
    d = gt.drop_hands(c, TARGETS, RUNS, np.random.default_rng(3))
    for role in ("dom", "non"):
        for state in ("active", "rest"):
            hand = gt.role_hand(c, role)
            up = gt.raised(c, hand)
            n = int((up if state == "active" else ~up).sum())
            if n == 0:
                continue
            assert gt.missing_share(d, role, state, ref=c) == pytest.approx(round(TARGETS[role][state] * n) / n)


def test_drop_hands_only_removes_and_respects_a_share_already_above_target():
    c = make_clip()
    c["xy"][30:90, gt.RH] = np.nan                                     # dominant hand missing in 60 of 80 active
    d = gt.drop_hands(c, TARGETS, RUNS, np.random.default_rng(0))
    assert np.isnan(d["xy"][30:90, gt.RH]).all()
    assert gt.missing_share(d, "dom", "active", ref=c) == pytest.approx(60 / 80)
    assert not (gt.hand_present(d, "right") & ~gt.hand_present(c, "right")).any()


def test_drop_hands_is_deterministic_under_a_seed():
    c = make_clip()
    a = gt.drop_hands(c, TARGETS, RUNS, np.random.default_rng(11))
    b = gt.drop_hands(c, TARGETS, RUNS, np.random.default_rng(11))
    e = gt.drop_hands(c, TARGETS, RUNS, np.random.default_rng(12))
    assert same(a, b) and not same(a, e)


def test_drop_hands_removes_whole_hands_in_runs():
    c = make_clip(T=300, rest_in=10, rest_out=10)
    d = gt.drop_hands(c, {"dom": {"active": 0.3, "rest": 0.0}, "non": {"active": 0.0, "rest": 0.0}},
                      {"dom": np.array([0.2]), "non": np.array([0.2])}, np.random.default_rng(0))
    miss = ~gt.hand_present(d, "right")
    assert np.isnan(d["xy"][miss][:, gt.RH]).all()
    lengths = [b - a for a, b in gt.runs(miss)]
    assert max(lengths) >= 6                                           # 0.2 s at 30 fps


# ----------------------------------------------------------------------------------------------- (b) jitter

def test_jitter_zero_is_identity_and_seeded():
    c = make_clip()
    assert same(gt.jitter(c, 0, 0, 0, rng=np.random.default_rng(0)), c)
    a = gt.jitter(c, 0.05, 0.02, 0.01, rng=np.random.default_rng(5))
    b = gt.jitter(c, 0.05, 0.02, 0.01, rng=np.random.default_rng(5))
    assert same(a, b) and not same(a, c)


def test_jitter_keeps_missing_points_missing_and_has_the_asked_size():
    c = make_clip(T=2000)
    c["xy"][100:200, gt.LH] = np.nan
    d = gt.jitter(c, 0.0, 0.0, 0.05, rng=np.random.default_rng(1))
    assert np.isnan(d["xy"][100:200, gt.LH]).all()
    sw = gt.shoulder_width_px(c)
    dx = (d["xy"][:, 11, 0] - c["xy"][:, 11, 0]) * c["width"] / sw
    assert np.std(dx) == pytest.approx(0.05, rel=0.1)
    e = gt.jitter(c, 0.04, 0.0, 0.0, rng=np.random.default_rng(1))    # shared offset: the hand moves as one piece
    off = (e["xy"][:, gt.RH] - c["xy"][:, gt.RH])[:500]
    assert np.allclose(off - off[:, :1], 0)


# ----------------------------------------------------------------------------------------------- (c) capture rate

def test_capture_rate_identity_and_frame_count():
    c = make_clip(fps=30.0)
    assert same(gt.capture_rate(c, 30.0), c)
    d = gt.capture_rate(make_clip(T=101, fps=25.0), 30.0)
    assert d["fps"] == 30.0 and len(d["xy"]) == 121 and d["t"][-1] == pytest.approx(4.0)


# ----------------------------------------------------------------------------------------------- (d) rest

def test_add_rest_reaches_the_lead_in_and_out_and_keeps_the_clip():
    c = make_clip(rest_in=3, rest_out=3)
    tmpl = gt.rest_template([make_clip()])
    d = gt.add_rest(c, 0.6, 0.7, tmpl, trans_s=0.2)
    li, lo = gt.lead_in_out_s(d)
    assert li == pytest.approx(0.6, abs=1.5 / 30) and lo == pytest.approx(0.7, abs=1.5 / 30)
    n_in = int(round((0.6 - gt.lead_in_out_s(c)[0]) * 30))
    assert np.allclose(np.nan_to_num(d["xy"][n_in:n_in + len(c["xy"])]), np.nan_to_num(c["xy"]))
    assert np.isnan(d["xy"][:n_in, 33:75]).all()
    assert np.all(np.diff(d["t"]) > 0)
    assert same(gt.add_rest(c, 0.0, 0.0, tmpl), c)                    # only adds


# ----------------------------------------------------------------------------------------------- (e) frame

def test_reframe_without_cropping_is_invisible_to_the_model():
    from rumooz_ml import dataset as ds

    cfg = ds.LoaderConfig(target_fps=25.0, max_gap_s=0.0, canvas_aspect=16 / 9, missing_xy=gc.MISS_XY)
    c = make_clip()
    c["xy"][40:50, gt.LH] = np.nan
    d = gt.reframe(c, 0.1, (0.5, 0.5), (480, 480), crop=True)          # small body: nothing leaves the frame
    assert np.array_equal(np.isnan(d["xy"]), np.isnan(c["xy"]))
    assert np.allclose(np.asarray(gc.prepare(c, cfg)), np.asarray(gc.prepare(d, cfg)), atol=1e-4)
    assert gt.shoulder_width_px(d) / 480 == pytest.approx(0.1)


def test_reframe_crops_hands_that_leave_the_frame():
    c = make_clip()
    d = gt.reframe(c, 0.5, (0.5, 0.3), (480, 480))                     # big body high up: resting hands fall out
    rest = ~gt.raised(c, "right")
    assert np.isnan(d["xy"][rest][:, gt.RH]).all()
    assert gt.hand_present(d, "right")[~rest].any()


# ----------------------------------------------------------------------------------------------- (f) elbows

def test_shift_elbows_moves_the_elbows_by_the_offset():
    c = make_clip()
    assert same(gt.shift_elbows(c, (0, 0), (0, 0)), c)
    d = gt.shift_elbows(c, (0.1, -0.25), (0.05, -0.2))
    for side, off in (("right", (0.1, -0.25)), ("left", (0.05, -0.2))):
        assert gt.elbow_offset(d, side) - gt.elbow_offset(c, side) == pytest.approx(np.array(off), abs=1e-9)
    assert np.allclose(np.nan_to_num(np.delete(d["xy"], [13, 14], 1)), np.nan_to_num(np.delete(c["xy"], [13, 14], 1)))


# ----------------------------------------------------------------------------------------------- reverse steps

def test_fill_gaps_fills_short_internal_gaps_only():
    c = make_clip()
    c["xy"][30:35, gt.RH] = np.nan          # 5 frames: filled at 0.3 s (9 frames)
    c["xy"][50:65, gt.RH] = np.nan          # 15 frames: too long
    c["xy"][:4, gt.LH] = np.nan             # at the start: never filled
    d = gt.fill_gaps(c, 0.3)
    assert np.isfinite(d["xy"][30:35, gt.RH]).all()
    assert np.isnan(d["xy"][50:65, gt.RH]).all() and np.isnan(d["xy"][:4, gt.LH]).all()
    assert same(gt.fill_gaps(c, 0.0), c)


def test_smooth_zero_is_identity_and_reduces_jitter_without_filling():
    c = gt.jitter(make_clip(), 0.0, 0.05, 0.05, rng=np.random.default_rng(0))
    c["xy"][40:44, gt.RH] = np.nan
    assert same(gt.smooth(c, 0.0), c)
    d = gt.smooth(c, 0.05)
    assert np.isnan(d["xy"][40:44, gt.RH]).all()

    def jit(x):
        a = x["xy"][2:, 11] - 2 * x["xy"][1:-1, 11] + x["xy"][:-2, 11]
        return np.nanmedian(np.linalg.norm(a, axis=-1))
    assert jit(d) < 0.5 * jit(c)


def test_trim_to_sign_cuts_the_rest_and_falls_back_when_too_short():
    c = make_clip(T=150, rest_in=40, rest_out=40)
    d, tr = gt.trim_to_sign(c, None)
    assert tr["method"] in ("rest", "whole_fallback")
    assert 0 <= tr["start"] <= tr["end"] < 150 and len(d["xy"]) == tr["end"] - tr["start"] + 1
    _, tr2 = gt.trim_to_sign(c, None, min_keep=0.99)
    assert tr2 == {"start": 0, "end": 149, "method": "whole_fallback"}


# ----------------------------------------------------------------------------------------------- composition

def fake_params() -> dict:
    tmpl = gt.rest_template([make_clip()]).tolist()
    per = {"hfad": None}
    return {"forward": {"hands": {"targets": TARGETS, "run_s": {k: v.tolist() for k, v in RUNS.items()}},
                        "capture_fps": 30.0, "rest": {"lead_in_s": 1.0, "lead_out_s": 1.0, "trans_s": 0.4},
                        "frame": {"sw_frac": 0.28, "centre": [0.5, 0.5], "size": [480, 480]},
                        "jitter": {k: {"sig_common": 0.02, "sig_point": 0.01, "sig_pose": 0.03} for k in per},
                        "jitter_all": {k: {"sig_common": 0.03, "sig_point": 0.01, "sig_pose": 0.04} for k in per},
                        "elbow": {k: {"dom": [0.1, -0.25], "non": [0.1, -0.25]} for k in per},
                        "rest_template": {k: tmpl for k in per}},
            "reverse": {"fill_max_gap_s": 0.3, "smooth_sigma_s": 0.05, "min_keep": 0.4}}


def test_forward_variants_are_deterministic_and_base_is_identity():
    P = fake_params()
    fp = gc.forward_params(P, "hfad")
    c = make_clip(fps=25.0)
    assert same(gc.apply_forward(c, gc.FORWARD["base"], fp, gc.clip_rng("hfad", "base", 0, 0)), c)
    for v, steps in gc.FORWARD.items():
        a = gc.apply_forward(c, steps, fp, gc.clip_rng("hfad", v, 0, 3))
        b = gc.apply_forward(c, steps, fp, gc.clip_rng("hfad", v, 0, 3))
        assert same(a, b), v
        if v != "base":
            assert not same(a, c), v
    assert gc.n_draws(gc.FORWARD["all"]) == gc.K_DRAWS and gc.n_draws(gc.FORWARD["rest"]) == 1
    assert all(gc.n_draws(s) == 1 for s in gc.REVERSE.values())


def test_reverse_raw_is_identity():
    c = make_clip()
    assert same(gc.apply_reverse(c, gc.REVERSE["raw"], fake_params()["reverse"], None), c)
    d = gc.apply_reverse(c, gc.REVERSE["all"], fake_params()["reverse"], None)
    assert len(d["xy"]) <= len(c["xy"])


# ----------------------------------------------------------------------------------------------- scorer

def test_clip_metrics_rank_ties_for_the_model_and_t11_only_on_pak_words():
    classes = [str(i) for i in range(100)]
    words = [gc.PAK_WORDS[0], "5"]
    classes[0] = gc.PAK_WORDS[0]
    lg = np.zeros((2, 2, 100))
    lg[0, 0, 0] = 1.0                       # draw 0: clip 0 right
    lg[1, 0, 7] = 2.0                       # draw 1: clip 0 second
    lg[:, 1, 5] = 0.0                       # clip 1: all tied -> rank 1 for the model
    m = gs.clip_metrics(lg, words, classes)
    assert m["rr"][0] == pytest.approx(0.75) and m["top1"][0] == pytest.approx(0.5)
    assert m["rr"][1] == 1.0
    assert np.isnan(m["t11"][1])


def c(d, se):
    return {"d": d, "se": se}


def test_verdict_branches():
    assert gs.verdict(c(0.05, 0.05), c(0.5, 0.01), c(0.5, 0.01))[0] == gc.V_CANNOT            # no clear gap
    assert gs.verdict(c(0.3, 0.05), c(0.10, 0.04), c(-0.2, 0.04))[0] == gc.V_SETUP         # forward
    assert gs.verdict(c(0.3, 0.05), c(-0.2, 0.04), c(0.10, 0.04))[0] == gc.V_SETUP         # reverse
    assert gs.verdict(c(0.3, 0.05), c(0.07, 0.04), c(-0.2, 0.04))[0] == gc.V_CANNOT           # 1.645 < z < 1.96
    assert gs.verdict(c(0.3, 0.05), c(-0.1, 0.04), c(-0.1, 0.04))[0] == gc.V_NOT
    assert gs.verdict(c(0.3, 0.05), c(-0.1, 0.04), c(-0.05, 0.04))[0] == gc.V_CANNOT          # one arm unclear


def fake_D(clean_base, clean_all, pak_raw, pak_all, noise=0.03, seed=0):
    """Fake per-clip RR (6 seeds) for the analyser: clean sets hfad / p205 (all 11 PakSign words + 20 others),
    PakSign 5 people x 11 words x 2 clips. Word effects shared across variants (so pairs are paired)."""
    rng = np.random.default_rng(seed)
    S = 6
    others = [f"x{i}" for i in range(20)]
    wfx = {w: rng.normal(0, 0.08) for w in [*gc.PAK_WORDS, *others]}

    def arr(words, lvl):
        base = np.array([lvl + wfx[w] for w in words])
        return np.clip(base[None] + rng.normal(0, noise, (S, len(words))), 0, 1)

    D = {"clean": {}, "pak": None}
    for s in ("hfad", "p205"):
        words = [*gc.PAK_WORDS, *others]
        e = {"words": words}
        for v in gc.FORWARD:
            lvl = clean_base if v == "base" else (clean_all if v in ("all", "all_f") else clean_base - 0.02)
            e[v] = {m: arr(words, lvl) for m in gs.METRICS}
        D["clean"][s] = e
    people = [f"P{i}" for i in range(1, 6)]
    words = [w for p in people for w in gc.PAK_WORDS for _ in range(2)]
    ppl = [p for p in people for w in gc.PAK_WORDS for _ in range(2)]
    pfx = {p: rng.normal(0, 0.05) for p in people}
    e = {"words": words, "people": ppl}
    for v in gc.REVERSE:
        lvl = pak_raw if v == "raw" else (pak_all if v == "all" else pak_raw + 0.01)
        a = arr(words, lvl) + np.array([pfx[p] for p in ppl])[None]
        e[v] = {m: np.clip(a, 0, 1) for m in gs.METRICS}
    D["pak"] = e
    return D


@pytest.mark.parametrize("args,expected", [
    ((0.70, 0.20, 0.20, 0.22), gc.V_SETUP),                 # degrading clean clips reproduces the whole gap
    ((0.70, 0.68, 0.20, 0.62), gc.V_SETUP),                 # cleaning PakSign recovers most of it
    ((0.70, 0.66, 0.20, 0.22), gc.V_NOT),     # neither arm gets near half
    ((0.70, 0.45, 0.20, 0.22), gc.V_CANNOT),                   # forward right at half
    ((0.40, 0.20, 0.40, 0.40), gc.V_CANNOT),                   # no gap on the matched words
])
def test_analyse_gives_each_verdict_on_fake_logits(args, expected):
    res = gs.analyse(fake_D(*args), n_boot=400)
    assert res["verdict"] == expected, (res["G"]["d"], res["Df"]["d"], res["Df"]["se"], res["Dr"]["d"], res["Dr"]["se"])
    assert set(res["F"]) == set(gc.FORWARD) - {"base"} and set(res["R"]) == set(gc.REVERSE) - {"raw"}
    assert res["G"]["d"] == pytest.approx(args[0] - args[2], abs=0.05)


def test_linear_rule_numbers_are_the_combination_of_their_parts():
    res = gs.analyse(fake_D(0.7, 0.4, 0.2, 0.3), n_boot=200)
    assert res["Df"]["d"] == pytest.approx(res["F"]["all"]["d"] - 0.5 * res["G"]["d"], abs=1e-9)
    assert res["Dr"]["d"] == pytest.approx(res["R"]["all"]["d"] - 0.5 * res["G"]["d"], abs=1e-9)


def test_render_runs_on_a_fake_result():
    res = gs.analyse(fake_D(0.7, 0.4, 0.2, 0.3), n_boot=100)
    md = gs.render(res, ["fake"])
    assert "VERDICT" in md and "D_f" in md


# ----------------------------------------------------------------------------------------------- freeze

def test_check_frozen_refuses_without_addendum(tmp_path):
    plan = tmp_path / "plan.md"
    plan.write_text("# plan\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no Addendum 1"):
        gc.check_frozen(plan=plan)


def _frozen_world(tmp_path, pak_text="## Addendum 7\nsee PHONE_GAP_PLAN.md\n"):
    import rep_common as rc

    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    body = "# plan\ntext\n"
    plan = tmp_path / "plan.md"
    plan.write_text(body + f"\n## Addendum 1\n\n- `a.txt` sha256 `{rc.text_sha256(tmp_path / 'a.txt')}`\n"
                           "- plan text frozen at commit `abcdef1`\n", encoding="utf-8")
    pak = tmp_path / "pak.md"
    pak.write_text(pak_text, encoding="utf-8")
    return plan, pak, body


def test_check_frozen_passes_and_refuses_on_change(tmp_path):
    plan, pak, body = _frozen_world(tmp_path)
    kw = dict(plan=plan, pak_plan=pak, root=tmp_path, git_body=lambda c: body, core=lambda: ["a.txt"])
    assert gc.check_frozen(**kw)["commit"] == "abcdef1"
    with pytest.raises(SystemExit, match="core files"):
        gc.check_frozen(**{**kw, "core": lambda: ["a.txt", "b.txt"]})
    with pytest.raises(SystemExit, match="differs from commit"):
        gc.check_frozen(**{**kw, "git_body": lambda c: body + "changed\n"})
    (tmp_path / "a.txt").write_text("y\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="changed or missing"):
        gc.check_frozen(**kw)


def test_check_frozen_needs_the_paksign_addendum(tmp_path):
    plan, pak, body = _frozen_world(tmp_path, pak_text="## Addendum 6\nHFAD_REP_PLAN\n")
    with pytest.raises(SystemExit, match="Addendum 7"):
        gc.check_frozen(plan=plan, pak_plan=pak, root=tmp_path, git_body=lambda c: body, core=lambda: ["a.txt"])


def test_scoring_a_test_set_is_refused_before_the_freeze(tmp_path, monkeypatch):
    import gap_score

    monkeypatch.setattr(gc, "PLAN", tmp_path / "no_plan.md")
    for name in gc.SETS:
        with pytest.raises(SystemExit, match="Addendum 1"):
            gap_score.score(name, [0], tmp_path)
    with pytest.raises(SystemExit, match="plumbing"):
        gap_score.score(gc.PLUMB, [0], tmp_path)


def test_core_files_cover_scripts_models_lists_and_every_clip():
    core = gc.core_files()
    for p in [*gc.SCRIPTS, *gc.LISTS, "results/analysis_phone_gap/calibration/params.json"]:
        assert p in core
    assert sum(p.endswith("__model.pt") for p in core) == 6
    assert sum(p.startswith("data/landmarks/") for p in core) == 100 + 41 + 100 + 273


# ----------------------------------------------------------------------------------------------- review v2 additions

def test_verdict_names_and_the_printed_suffix():
    assert gc.VERDICTS == ("MODELLED SET-UP EXPLAINS MOST OF THE GAP", "MODELLED SET-UP DOES NOT EXPLAIN THE GAP",
                           "CANNOT TELL")
    assert gc.label(gc.V_NOT) == "MODELLED SET-UP DOES NOT EXPLAIN THE GAP (people, sign form, or set-up we did not model)"
    assert gc.label(gc.V_SETUP) == gc.V_SETUP
    md = gs.render(gs.analyse(fake_D(0.70, 0.66, 0.20, 0.22), n_boot=200), ["fake"])
    assert "(people, sign form, or set-up we did not model)" in md and "MOSTLY" not in md


def test_reverse_all_smooths_then_cuts_without_filling():
    assert gc.REVERSE["all"] == ("R3", "R1")
    assert list(gc.REVERSE) == ["raw", "trim", "fill", "smooth", "all"]
    c = make_clip(T=150, rest_in=40, rest_out=40)
    c["xy"][70:73, gt.RH] = np.nan
    rp = fake_params()["reverse"]
    info = {}
    d = gc.apply_reverse(c, gc.REVERSE["all"], rp, None, info)
    tr = info["trim"]
    assert len(d["xy"]) == tr["end"] - tr["start"] + 1
    k = 70 - tr["start"]
    if 0 <= k < len(d["xy"]):
        assert np.isnan(d["xy"][k, gt.RH]).all()          # the gap is NOT filled in "all"
    expect = gt.trim_to_sign(gt.smooth(c, rp["smooth_sigma_s"]), None, rp["min_keep"])[1]
    assert tr == expect                                    # the recorded range is the one used, on the smoothed clip


def test_overshoot_flag_is_reported_and_does_not_change_the_verdict():
    res = gs.analyse(fake_D(0.70, 0.05, 0.20, 0.22), n_boot=300)   # degrading costs 0.65, the gap is 0.5
    assert res["overshoot"] and res["verdict"] == gc.V_SETUP
    assert "harsher than the phone" in gs.render(res, ["fake"])
    res2 = gs.analyse(fake_D(0.70, 0.20, 0.20, 0.22), n_boot=300)
    assert not res2["overshoot"] and res2["verdict"] == gc.V_SETUP


def test_hassan_gap_uses_its_shared_words_on_both_sides():
    D = fake_D(0.7, 0.4, 0.2, 0.3)
    hw = list(gc.PAK_WORDS[:4]) + [f"x{i}" for i in range(6)]
    D["clean"]["hassan"] = {"words": hw, **{v: {m: np.full((6, len(hw)), 0.6) for m in gs.METRICS} for v in gc.FORWARD}}
    res = gs.analyse(D, n_boot=200)
    assert res["G_by_set"]["hassan"]["words"] == list(gc.PAK_WORDS[:4])
    assert len(res["G_by_set"]["hfad"]["words"]) == len(gc.PAK_WORDS)


def test_too_many_nan_replicates_are_refused():
    D = fake_D(0.7, 0.4, 0.2, 0.3)
    for s in D["clean"]:                                   # clean clips on only ONE PakSign word
        e = D["clean"][s]
        keep = np.array([w == gc.PAK_WORDS[0] or w.startswith("x") for w in e["words"]])
        D["clean"][s] = {"words": list(np.asarray(e["words"])[keep]),
                         **{v: {m: e[v][m][:, keep] for m in gs.METRICS} for v in gc.FORWARD}}
    with pytest.raises(SystemExit, match="NaN"):
        gs.analyse(D, n_boot=300)


class FakeGit:
    """git stand-in: HEAD holds `head` files; diff --quiet returns `dirty`."""

    def __init__(self, head: dict[str, bytes], dirty: int = 0):
        self.head, self.dirty = head, dirty

    def __call__(self, args):
        if args[:2] == ["diff", "--quiet"]:
            return self.dirty, b""
        if args[:1] == ["rev-parse"]:
            return 0, b"abc1234\n"
        if args[0] == "show":
            p = args[1].split(":", 1)[1]
            return (0, self.head[p]) if p in self.head else (128, b"")
        raise AssertionError(args)


def _guard_world(tmp_path):
    import hashlib

    plan, pak = tmp_path / "plan.md", tmp_path / "pak.md"
    plan.write_bytes(b"plan\n## Addendum 1\n")
    pak.write_bytes(b"pak\n## Addendum 7\nPHONE_GAP_PLAN\n")
    code = {"scripts/gap_stats.py": b"x = 1\n", "rumooz_ml/dataset.py": b"y = 2\n"}
    frozen = {"files": {p: hashlib.sha256(b).hexdigest() for p, b in code.items()}}
    head = {gc.PLAN_REL: plan.read_bytes(), "docs/ml/PAKSIGN_TEST_PLAN.md": pak.read_bytes(), **code}
    kw = dict(name="hfad", out=tmp_path / "scores", params_path=gc.PARAMS, frozen=frozen, plan=plan, pak_plan=pak)
    return kw, head


def test_scoring_guards_pass_on_a_clean_frozen_world(tmp_path):
    kw, head = _guard_world(tmp_path)
    assert gc.scoring_guards(git=FakeGit(head), **kw) == []


def test_scoring_guard_refuses_other_params(tmp_path):
    kw, head = _guard_world(tmp_path)
    probs = gc.scoring_guards(git=FakeGit(head), **{**kw, "params_path": tmp_path / "other.json"})
    assert any("--params" in p for p in probs)


def test_scoring_guard_refuses_a_dirty_tree(tmp_path):
    kw, head = _guard_world(tmp_path)
    assert any("working tree" in p for p in gc.scoring_guards(git=FakeGit(head, dirty=1), **kw))


def test_scoring_guard_refuses_uncommitted_addenda(tmp_path):
    kw, head = _guard_world(tmp_path)
    kw["pak_plan"].write_bytes(b"pak\n## Addendum 7\nPHONE_GAP_PLAN\nedited after the commit\n")
    assert any("PAKSIGN_TEST_PLAN" in p for p in gc.scoring_guards(git=FakeGit(head), **kw))
    kw2, head2 = _guard_world(tmp_path)
    del head2[gc.PLAN_REL]
    assert any("PHONE_GAP_PLAN" in p for p in gc.scoring_guards(git=FakeGit(head2), **kw2))


def test_scoring_guard_refuses_a_second_scoring(tmp_path):
    kw, head = _guard_world(tmp_path)
    kw["out"].mkdir()
    (kw["out"] / "hfad__seed-0.npz").write_bytes(b"")
    assert any("scored once" in p for p in gc.scoring_guards(git=FakeGit(head), **kw))
    assert gc.scoring_guards(git=FakeGit(head), **{**kw, "name": "hassan"}) == []


def test_scoring_guard_checks_rumooz_ml_files_at_the_commit(tmp_path):
    kw, head = _guard_world(tmp_path)
    head["rumooz_ml/dataset.py"] = b"y = 3\n"
    probs = gc.scoring_guards(git=FakeGit(head), **kw)
    assert any("frozen code files differ" in p and "rumooz_ml/dataset.py" in p for p in probs)
    head["rumooz_ml/dataset.py"] = b"y = 2\r\n"              # line endings do not count
    assert gc.scoring_guards(git=FakeGit(head), **kw) == []


def test_gap_score_applies_the_guards_after_the_freeze_check(tmp_path, monkeypatch):
    import gap_score

    monkeypatch.setattr(gc, "check_frozen", lambda *a, **k: {"files": {}})
    monkeypatch.setattr(gc, "scoring_guards", lambda *a, **k: ["fake refusal"])
    with pytest.raises(SystemExit, match="fake refusal"):
        gap_score.score("paksign", [0], tmp_path)


def test_addendum_headings_count_only_at_the_start_of_a_line(tmp_path):
    text = "# plan\nthe plan has `## Addendum 1`; see\n> ## Addendum 7: draft\nPHONE_GAP_PLAN\n"
    assert gc.section(text, "## Addendum 1") is None
    assert not gc.paksign_addendum_ok(text)
    plan = tmp_path / "plan.md"
    plan.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit, match="no Addendum 1"):
        gc.check_frozen(plan=plan)
    assert gc.paksign_addendum_ok("x\r\n## Addendum 7: sixth use\r\nsee PHONE_GAP_PLAN.md\r\n## Addendum 8\r\n")
    assert not gc.paksign_addendum_ok("## Addendum 7\nother plan\n## Addendum 8\nPHONE_GAP_PLAN\n")
