"""Stage Y (PSL_SENTENCE_PLAN.md, Addendum 41): the run table, the cut (40 + 39, apart, seeded, equal to the config),
the one / second signer of every poor word, the guard (no test-signer clip, no other signer's poor-word clip, no WLPSL
clip can be read), the signer statistics (rich words only; exact numbers on a hand-made case), every transform on
hand-made arrays (offset swap, shift, path with fades, warp, noise size, missing points), the composer (deterministic,
about half made-up examples for poor words, none for rich words, base = KComposer) and the scorer (withholding when runs
are missing). The extra pack (42 MB) and the small JSON files are read when they exist; no torch."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))

from rumooz_ml.psl_sent.b_data import BGuard, ForbiddenClipError  # noqa: E402
from rumooz_ml.psl_sent.d_compose import person_of_key  # noqa: E402
from rumooz_ml.psl_sent.features import LHAND, RHAND, PointSeq, Prepared  # noqa: E402
from rumooz_ml.psl_sent.k_data import KComposer  # noqa: E402
from rumooz_ml.psl_sent.pack import Clip  # noqa: E402
from rumooz_ml.psl_sent.y_data import (ARMS, CH_LSHAPE, CH_LWRIST, CH_RWRIST, CUTS, MADE_ARMS, N_CH, N_RUNS,  # noqa: E402
                                       SEEDS, Y_CUT, YComposer, YStats, all_runs, check_cut, check_spec,
                                       check_tests_apart, cosine_waves, cut_doc_from, draw_halves, fade_envelope,
                                       frame_delta, made_up_seq, noise_const, noise_shape, part_path, rank_of,
                                       read_json_file, run_name, run_seed, same_doc, sign_range,
                                       stats_from_clips, warp_positions, warp_seq, y_plan)

CFG = ROOT / "configs/psl_sent"
EXTRA = ROOT / "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"
CUT_FILE = ROOT / Y_CUT
need_data = pytest.mark.skipif(not (EXTRA.exists() and CUT_FILE.exists()), reason="extra pack or y_cut.json not here")


# ------------------------------------------------------------------ the run table
def test_the_48_runs():
    runs = all_runs()
    names = [run_name(*r) for r in runs]
    assert len(runs) == N_RUNS == 48 and len(set(names)) == 48
    assert {(r[0], r[1], r[2]) for r in runs} == {(a, c, s) for a in ARMS for c in CUTS for s in SEEDS}
    assert all(r[3] == 3000 for r in runs) and runs[0] == ("base", "A", 0, 3000)
    assert names[:8] == [f"Y1_{a}_cA_s0_3000" for a in ARMS] and "Y1_real2_cB_s2_3000" in names
    for r in runs:
        check_spec(*r[:3])
        assert run_seed(*r[:3]) == r[2]
    assert run_name("path", "B", "1", 20) == "Y1_path_cB_s1_20"


@pytest.mark.parametrize("bad", [("basee", "A", "0"), ("base", "C", "0"), ("base", "A", "3"), ("path", "a", "1"),
                                 ("noise", "B", "-1"), ("real2", "A", "x")])
def test_check_spec_refuses(bad):
    import y_run_grid as YG
    with pytest.raises(ValueError):
        check_spec(*bad)
    with pytest.raises(ValueError):
        YG.parse_item(":".join(bad) + ":3000")


def test_rehearsal_runs_cover_every_path():
    import y_pack as YP
    import y_run_grid as YG
    src = (ROOT / "scripts/psl_sent/y_kaggle_driver.py").read_text(encoding="utf-8")
    vals = {t.id: n.value for n in ast.parse(src).body if isinstance(n, ast.Assign) for t in n.targets
            if isinstance(t, ast.Name)}
    assert ast.literal_eval(vals["REHEARSAL"]) is False and ast.literal_eval(vals["RUNS"]) is None
    runs = [YG.parse_item(f"{r}:20") for r in ast.literal_eval(vals["REHEARSAL_RUNS"])]
    assert {r[0] for r in runs} == set(ARMS)                                # every arm's code path
    assert {r[1] for r in runs} == set(CUTS) and {r[2] for r in runs} == set(SEEDS)
    assert ast.literal_eval(vals["N_RUNS"]) == N_RUNS and "STEPS, BATCH, MAX_LEN, WORKERS, RETRIES = 3000, 32," in src
    assert src.count(YP.REHEARSAL_LINE) == 1


# ------------------------------------------------------------------ the cut
def test_draw_halves_hand_made():
    words = [f"w{i:02d}" for i in range(79)]
    a, b = draw_halves(list(reversed(words)))
    assert (a, b) == draw_halves(words) and len(a) == 40 and len(b) == 39
    assert not set(a) & set(b) and set(a) | set(b) == set(words)
    perm = np.random.default_rng(20261207).permutation(79)
    assert a == [words[int(i)] for i in perm[:40]] and b == [words[int(i)] for i in perm[40:]]


@pytest.fixture(scope="module")
def w34():
    from rumooz_ml.psl_sent.w_data import check_w34_inputs
    signers, rows, problems = check_w34_inputs(EXTRA, CFG / "d_signers.json", CFG / "d_words.csv")
    assert problems == []
    return signers, rows


@need_data
def test_cut_is_40_and_39_apart_seeded_and_equals_the_config(w34):
    signers, rows = w34
    doc = read_json_file(CUT_FILE)
    assert check_cut(doc) == []
    assert same_doc(doc, cut_doc_from(EXTRA, CFG / "d_signers.json", signers, rows))
    assert len(doc["half_A"]) == 40 and len(doc["half_B"]) == 39 and not set(doc["half_A"]) & set(doc["half_B"])
    assert doc["kept_words"] == ["j", "z"] and len(doc["words"]) == 81
    curve = read_json_file(CFG / "w_curve.json")["runs"]["n26_o0"]["signer_count"]     # stage W's own counts
    assert sorted(w for w, n in curve.items() if 8 <= n <= 12) == doc["eligible_words"]
    el = sorted(doc["eligible_words"])
    perm = np.random.default_rng(20261207).permutation(79)
    assert doc["half_A"] == [el[int(i)] for i in perm[:40]]
    assert doc["runs"]["A_s0"]["poor_words"] == sorted(doc["half_A"]) == doc["runs"]["B_s2"]["rich_words"]
    # the three seeds choose different signers (seeded, not the same draw three times)
    ones = [tuple(doc["runs"][f"A_s{s}"]["one_signer"].values()) for s in SEEDS]
    assert len(set(ones)) == 3
    broken = json.loads(json.dumps(doc))
    w = broken["runs"]["A_s1"]["poor_words"][0]
    broken["runs"]["A_s1"]["second_signer"][w] = broken["runs"]["A_s1"]["one_signer"][w]
    assert check_cut(broken)


@need_data
@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_poor_words_have_one_signer_base_two_real2(w34, cut, seed):
    signers, rows = w34
    doc = read_json_file(CUT_FILE)
    test = set(signers["test"])
    pb = y_plan(doc, rows, "base", cut, seed)
    p2 = y_plan(doc, rows, "real2", cut, seed)
    pm = y_plan(doc, rows, "path", cut, seed)
    assert pm["train_ids"] == pb["train_ids"] and pm["forbidden"] == pb["forbidden"]      # made-up arms = base clips
    run = doc["runs"][f"{cut}_s{seed}"]
    for w in pb["poor_words"]:
        pers_b = {person_of_key(k) for k in pb["train_ids"] if pb["target"][k] == w}
        pers_2 = {person_of_key(k) for k in p2["train_ids"] if p2["target"][k] == w}
        assert pers_b == {run["one_signer"][w]} and len(pers_2) == 2
        assert pers_2 == {run["one_signer"][w], run["second_signer"][w]}
        assert pb["n_train_signers"][w] == 1 and p2["n_train_signers"][w] == 2
    for w in pb["rich_words"] + pb["kept_words"]:
        assert pb["n_train_signers"][w] == len(doc["training_signers_per_word"][w]) == p2["n_train_signers"][w]
    assert not {person_of_key(k) for k in pb["train_ids"] + p2["train_ids"]} & test
    assert len(pb["test_ids"]) == 853 and {person_of_key(k) for k in pb["test_ids"]} <= test
    kinds = [pb["test_kind"][k] for k in pb["test_ids"]]
    n_poor = sum(1 for k in pb["test_ids"] if pb["test_target"][k] in set(pb["poor_words"]))
    assert kinds.count("poor") == n_poor and kinds.count("other") == 0 and n_poor in (437, 416)
    check_tests_apart(pb["train_ids"], pb["test_ids"])
    with pytest.raises(ForbiddenClipError):
        check_tests_apart(pb["train_ids"] + pb["test_ids"][:1], pb["test_ids"])


@need_data
def test_guard_refuses_test_other_poor_and_wlpsl_clips(w34):
    from rumooz_ml.psl_sent.pack import PointsPack
    signers, rows = w34
    doc = read_json_file(CUT_FILE)
    test = set(signers["test"])
    plan = y_plan(doc, rows, "real2", "B", 1)
    run = doc["runs"]["B_s1"]
    w = plan["poor_words"][0]
    keep = {run["one_signer"][w], run["second_signer"][w]}
    other_poor = next(r["key"] for r in rows if r["source"] == "w34" and r["word"] == w
                      and r["person"] not in keep | test)
    test_clip = next(r["key"] for r in rows if r["source"] == "w34" and r["person"] in test)
    wlpsl = next(r["key"] for r in rows if r["source"] == "wlpsl")
    assert {other_poor, test_clip, wlpsl} <= plan["forbidden"]
    assert set(plan["test_ids"]) <= plan["forbidden"] and not set(plan["train_ids"]) & plan["forbidden"]
    assert len(plan["train_ids"]) + len(plan["forbidden"]) == len(rows)
    pack = PointsPack(EXTRA, guard=BGuard(plan["forbidden"], {}))
    for k in (other_poor, test_clip, wlpsl):
        with pytest.raises(ForbiddenClipError):
            pack.raw(k)
    mine = next(k for k in plan["train_ids"] if plan["target"][k] == w)
    assert pack.raw(mine).key == mine                                      # a training clip is read
    # a broken document (a test signer as the one signer) is refused
    broken = json.loads(json.dumps(doc))
    broken["runs"]["B_s1"]["one_signer"][w] = sorted(test)[0]
    with pytest.raises(ForbiddenClipError):
        y_plan(broken, rows, "base", "B", 1)


# ------------------------------------------------------------------ hand-made clips
def hand_points(t: int, wrist: tuple, scale: float = 0.2) -> np.ndarray:
    """(t, 21, 2): a fixed hand shape around `wrist` (point 0 = wrist)."""
    ang = np.linspace(0, np.pi, 20)
    pts = np.zeros((21, 2))
    pts[1:, 0] = scale * np.cos(ang) * np.linspace(0.5, 1.0, 20)
    pts[1:, 1] = -scale * np.sin(ang) * np.linspace(0.5, 1.0, 20)
    return np.repeat((pts + np.array(wrist))[None], t, axis=0)


def make_clip(key: str, t: int = 30, body_x: float = 0.0, cut=(5, 24), seed: int | None = None,
              lhand: bool = True) -> Clip:
    xy = np.zeros((t, 49, 2), np.float32)
    body = np.array([[0, -1], [0.5, 0], [-0.5, 0], [0.7, 0.6], [-0.7, 0.6], [0.6, 1.1], [-0.6, 1.1]], np.float32)
    xy[:, 0:7] = body[None]
    xy[:, 0, 0] += body_x
    xy[:, LHAND] = hand_points(t, (0.6, 1.1))
    xy[:, RHAND] = hand_points(t, (-0.6, 1.1))
    if seed is not None:
        xy += np.random.default_rng(seed).normal(0, 0.03, size=xy.shape).astype(np.float32)
    found = np.ones((t, 49), bool)
    if not lhand:
        found[:, LHAND] = False
    xy[~found] = 0.0
    return Clip(key, key.split("/")[-1], key.split("/")[1], Prepared(PointSeq(xy, found), np.arange(t) / 25.0, "ok"),
                cut[0], cut[1], True)


def key_of(word: str, person: str, i: int = 1) -> str:
    return f"w34/{word}/{person}_sample_{i:02d}"


def stats_by_hand(offsets: dict, shift: dict | None = None, shape: dict | None = None) -> YStats:
    persons = sorted(offsets)
    return YStats(["r"], persons, {p: ["r"] for p in persons}, offsets, shift or {}, shape or {},
                  {k: np.zeros((N_CH, 2)) for k in ("swap", "shift", "shape")})


# ------------------------------------------------------------------ the statistics
def test_sign_range_and_part_path():
    c = make_clip(key_of("a", "Person_002"))
    assert sign_range(c) == (5, 24)
    short = Clip(c.key, c.signer, c.gloss, c.prepared, 5, 9, True)
    assert sign_range(short) == (0, 29)                                    # fewer than 8 frames: the whole clip
    p = part_path(c.seq, 5, 24)
    assert p.shape == (32, N_CH, 2)
    assert np.allclose(p[:, 0:7], c.seq.xy[0, 0:7]) and np.allclose(p[:, CH_LWRIST], [0.6, 1.1], atol=1e-6)
    assert np.isclose(np.abs(p[:, CH_LSHAPE]).max(), 1.0)                  # hand size units
    c2 = make_clip(key_of("a", "Person_002"), lhand=False)
    p2 = part_path(c2.seq, 5, 24)
    assert np.isnan(p2[:, CH_LWRIST]).all() and np.isnan(p2[:, CH_LSHAPE]).all() and not np.isnan(p2[:, CH_RWRIST]).any()


def test_statistics_exact_on_a_hand_made_case():
    # nose x per (word, signer), constant over time: every word's mean is 0.1 (P4 has 2 rich words: left out)
    xs = {("r1", "P1"): 0.0, ("r1", "P2"): 0.1, ("r1", "P3"): 0.2, ("r2", "P1"): 0.3, ("r2", "P2"): 0.1,
          ("r2", "P3"): -0.1, ("r3", "P1"): 0.1, ("r3", "P2"): 0.1, ("r3", "P3"): 0.1, ("r1", "P4"): 5.0,
          ("r2", "P4"): 5.0}
    clips = {}
    for (w, p), x in xs.items():
        clips.setdefault(w, []).append(make_clip(key_of(w, p), body_x=x))
    st = stats_from_clips(clips, ["r1", "r2", "r3"], person_of=lambda k: person_of_key(k))
    assert st.persons == ["P1", "P2", "P3"] and st.words == ["r1", "r2", "r3"] and st.left_out == {"P4": 2}
    ap = lambda v: pytest.approx(v, abs=1e-6)                              # noqa: E731  (float32 points)
    assert st.offset["P1"][0, 0] == ap(1 / 30) and st.offset["P2"][0, 0] == ap(0.0) and "P4" not in st.offset
    assert st.shift[("r1", "P1")][0, 0] == ap(-4 / 30) and st.shift[("r2", "P1")][0, 0] == ap(5 / 30)
    assert st.shift[("r3", "P3")][0, 0] == ap(1 / 30)
    assert np.allclose(st.shape[("r1", "P1")][:, 0, 0], 0.0, atol=1e-6) and np.allclose(st.offset["P3"][1:7], 0.0)
    # sizes: swap = RMS over ordered pairs of offset differences (offsets 1/30, 0, -1/30 on nose x)
    assert st.sizes["swap"][0, 0] == ap(np.sqrt(2) / 30)
    assert st.sizes["shift"][0, 0] == ap(np.sqrt(84) / 90)
    no_p4 = {w: [c for c in cl if person_of_key(c.key) != "P4"] for w, cl in clips.items()}
    st2 = stats_from_clips(no_p4, ["r1", "r2", "r3"])
    assert all(np.array_equal(st.offset[p], st2.offset[p], equal_nan=True) for p in st.persons)   # P4 moved no mean


def test_statistics_use_rich_words_only():
    rng = np.random.default_rng(3)
    rich = ["rich1", "rich2", "rich3"]
    clips = {w: [make_clip(key_of(w, p), seed=int(rng.integers(1000))) for p in ("P1", "P2", "P3", "P4")] for w in rich}
    clips["poor"] = [make_clip(key_of("poor", "P1"), seed=5)]
    a = stats_from_clips(clips, rich)
    clips["poor"] = [make_clip(key_of("poor", "P1"), body_x=9.0, seed=77), make_clip(key_of("poor", "P9"), seed=8)]
    b = stats_from_clips(clips, rich)
    assert a.persons == b.persons == ["P1", "P2", "P3", "P4"] and "poor" not in a.words and "P9" not in b.persons
    for p in a.persons:
        assert np.array_equal(a.offset[p], b.offset[p], equal_nan=True)
    for k in a.shape:
        assert np.array_equal(a.shape[k], b.shape[k], equal_nan=True)
        assert np.array_equal(a.shift[k], b.shift[k], equal_nan=True)
    for k in a.sizes:
        assert np.array_equal(a.sizes[k], b.sizes[k])
    # changing a RICH clip does change them
    clips["rich1"][0] = make_clip(key_of("rich1", "P1"), body_x=0.5, seed=1)
    c = stats_from_clips(clips, rich)
    assert not np.allclose(np.nan_to_num(c.offset["P1"]), np.nan_to_num(a.offset["P1"]))


# ------------------------------------------------------------------ the transforms
def test_offset_swap_exact_numbers_and_missing_points():
    c = make_clip(key_of("p", "P1"))
    c.seq.found[3:6, 4] = False                                            # a body point missing for 3 frames
    c.seq.xy[3:6, 4] = 0.0
    c.seq.found[10:12, LHAND] = False                                      # the left hand missing for 2 frames
    c.seq.xy[10:12, LHAND] = 0.0
    o1, o2 = np.zeros((N_CH, 2)), np.zeros((N_CH, 2))
    o1[0] = (0.1, -0.2)
    o2[0] = (0.3, 0.1)
    o2[4] = (0.05, 0.05)
    o2[CH_LWRIST] = (0.2, -0.1)
    o2[CH_RWRIST] = (np.nan, np.nan)                                       # the donor never showed his right hand
    st = stats_by_hand({"P1": o1, "P2": o2})
    out = made_up_seq(c.seq, 5, 24, "offset", st, "P1", "P2", "r", 0.0)
    want = c.seq.xy.astype(np.float64).copy()
    want[:, 0] += (0.2, 0.3)
    want[:, 4] += (0.05, 0.05)
    want[:, LHAND] += (0.2, -0.1)
    want[~c.seq.found] = 0.0
    assert np.allclose(out.xy, want, atol=1e-6)
    assert np.array_equal(out.found, c.seq.found) and np.all(out.xy[~out.found] == 0)
    assert np.allclose(out.xy[:, RHAND], c.seq.xy[:, RHAND])               # unknown part: no change
    # a real signer without statistics: no offset term at all
    out2 = made_up_seq(c.seq, 5, 24, "offset", st, "P7", "P2", "r", 0.0)
    assert np.allclose(out2.xy, c.seq.xy)


def test_shape_change_rebuilds_the_hand_around_its_wrist():
    c = make_clip(key_of("p", "P1"))
    o1, o2 = np.zeros((N_CH, 2)), np.zeros((N_CH, 2))
    o2[CH_LSHAPE.start + 5] = (0.1, 0.0)                                   # shape point 5 of the left hand
    o2[CH_LSHAPE.start] = (0.3, 0.3)                                       # the wrist's own shape change is ignored
    out = made_up_seq(c.seq, 5, 24, "offset", stats_by_hand({"P1": o1, "P2": o2}), "P1", "P2", "r", 0.0)
    h, h2 = c.seq.xy[:, LHAND].astype(np.float64), out.xy[:, LHAND].astype(np.float64)
    size = np.linalg.norm(h - h[:, :1], axis=-1).max(-1)
    exp = h.copy()
    exp[:, 5] += np.array([0.1, 0.0]) * size[:, None]
    assert np.allclose(h2, exp, atol=1e-6) and np.allclose(h2[:, 0], h[:, 0])


def test_shift_and_path_add_what_they_should():
    c = make_clip(key_of("p", "P1"), t=40, cut=(10, 29))
    o1, o2 = np.zeros((N_CH, 2)), np.zeros((N_CH, 2))
    o2[0] = (0.1, 0.0)
    sh = np.zeros((N_CH, 2))
    sh[0] = (0.0, 0.2)
    shape = np.zeros((32, N_CH, 2))
    shape[:, 0, 0] = 1.0
    st = stats_by_hand({"P1": o1, "P2": o2}, {("r", "P2"): sh}, {("r", "P2"): shape})
    base = c.seq.xy[:, 0].astype(np.float64)
    out_s = made_up_seq(c.seq, 10, 29, "shift", st, "P1", "P2", "r", 0.0)
    assert np.allclose(out_s.xy[:, 0] - base, [0.1, 0.2], atol=1e-6)          # offset swap + shift, every frame
    out_p = made_up_seq(c.seq, 10, 29, "path", st, "P1", "P2", "r", 0.0)
    d = out_p.xy[:, 0].astype(np.float64) - base
    env = fade_envelope(20)
    assert np.allclose(d[:10], [0.1, 0.2], atol=1e-6) and np.allclose(d[30:], [0.1, 0.2], atol=1e-6)
    assert np.allclose(d[10:30, 0], 0.1 + env, atol=1e-6) and np.allclose(d[10:30, 1], 0.2, atol=1e-6)
    assert env[0] == 0 and env[-1] == 0 and env[10] == 1.0
    assert np.allclose(out_p.xy[:, 1:7], c.seq.xy[:, 1:7])                     # other body points untouched
    fd = frame_delta(40, 10, 29, None, shape)
    assert np.allclose(fd[:10], 0) and np.allclose(fd[30:], 0)


def test_warp_keeps_length_ends_and_is_monotone():
    for amp in (-0.6, -0.3, 0.0, 0.25, 0.6):
        pos = warp_positions(20, amp)
        assert pos[0] == 0.0 and pos[-1] == 19.0 and np.all(np.diff(pos) > 0)
    t = 40
    c = make_clip(key_of("p", "P1"), t=t, cut=(10, 29))
    c.seq.xy[:, 0, 0] = np.arange(t, dtype=np.float32)                    # nose x = frame number
    out = warp_seq(c.seq, 10, 29, 0.5)
    assert len(out) == t and np.array_equal(out.found, c.seq.found)
    x = out.xy[:, 0, 0]
    assert np.allclose(x[:11], np.arange(11)) and np.allclose(x[29:], np.arange(29, t))
    assert np.all(np.diff(x[10:30]) > 0) and not np.allclose(x[10:30], np.arange(10, 30))
    exp = 10 + warp_positions(20, 0.5)
    assert np.allclose(x[10:30], exp, atol=1e-4)
    # missing points stay missing
    c.seq.found[15:18, LHAND] = False
    c.seq.xy[15:18, LHAND] = 0.0
    out2 = warp_seq(c.seq, 10, 29, -0.6)
    assert not out2.found[10:30, LHAND.start].all() and np.all(out2.xy[~out2.found] == 0)
    all_ = made_up_seq(c.seq, 10, 29, "all", stats_by_hand({"P1": np.zeros((N_CH, 2)), "P2": np.zeros((N_CH, 2))},
                                                          {}, {}), "P1", "P2", "r", 0.4)
    assert len(all_) == t and np.all(all_.xy[~all_.found] == 0)


def test_noise_has_the_stated_size():
    rng = np.random.default_rng(0)
    sizes = {"swap": np.full((N_CH, 2), 0.06), "shift": np.full((N_CH, 2), 0.08), "shape": np.full((N_CH, 2), 0.1)}
    sizes["shape"][9] = 0.0                                                 # e.g. a shape wrist
    consts = np.stack([noise_const(rng, sizes) for _ in range(3000)])
    assert np.allclose(consts.std(axis=0), 0.1, rtol=0.08)                  # sqrt(0.06^2 + 0.08^2)
    shapes = np.stack([noise_shape(rng, sizes) for _ in range(3000)])       # (n, 32, 51, 2)
    assert np.allclose(shapes.mean(axis=1), 0.0, atol=1e-12)                # each draw has mean zero over time
    ms = (shapes ** 2).mean(axis=(0, 1))
    assert np.allclose(np.sqrt(ms[10:]), 0.1, rtol=0.08) and np.all(shapes[:, :, 9] == 0)
    w = cosine_waves()
    assert w.shape == (3, 32) and np.allclose(w.mean(axis=1), 0) and np.allclose((w ** 2).mean(axis=1), 0.5)
    c = make_clip(key_of("p", "P1"))
    c.seq.found[3:6, 2] = False
    c.seq.xy[3:6, 2] = 0.0
    st = stats_by_hand({"P1": np.zeros((N_CH, 2)), "P2": np.zeros((N_CH, 2))})
    st.sizes = sizes
    out = made_up_seq(c.seq, 5, 24, "noise", st, "P1", "P2", "r", 0.0, np.random.default_rng(1))
    assert np.array_equal(out.found, c.seq.found) and np.all(out.xy[~out.found] == 0)
    assert not np.allclose(out.xy, c.seq.xy)


# ------------------------------------------------------------------ the composer
def composer_data():
    persons = ("Person_002", "Person_003", "Person_004")
    clips = {"a": [make_clip(key_of("a", "Person_002"), seed=1)]}                          # the poor word
    for j, w in enumerate(("b", "c", "d")):                                                 # three rich words
        clips[w] = [make_clip(key_of(w, p), seed=10 * (j + 1) + i) for i, p in enumerate(persons)]
    return clips, ["a", "b", "c", "d"]


@pytest.mark.parametrize("arm", MADE_ARMS)
def test_composer_half_made_up_for_poor_words_none_for_rich(arm):
    clips, tokens = composer_data()
    st = stats_from_clips(clips, ["b", "c", "d"])
    comp = YComposer(clips, tokens, 600, 0, arm=arm, poor_words=["a"], stats=st)
    made = {t: 0 for t in tokens}
    seen = {t: 0 for t in tokens}
    for i in range(320):
        f, toks, kind, _ = comp.example_counted(i)
        seen[toks[0]] += 1
        src = kind.split(":")[0]
        assert src in ("real", arm)
        made[toks[0]] += src == arm
    assert made["b"] == made["c"] == made["d"] == 0 and seen["a"] > 50
    assert 0.35 < made["a"] / seen["a"] < 0.65
    for i in (0, 7, 33):
        x1, t1, k1, _ = comp.example_counted(i)
        x2, t2, k2, _ = YComposer(clips, tokens, 600, 0, arm=arm, poor_words=["a"], stats=st).example_counted(i)
        assert np.array_equal(x1, x2) and t1 == t2 and k1 == k2
    assert not np.array_equal(comp.example_counted(0)[0], comp.example_counted(0, phase=1)[0])


@pytest.mark.parametrize("arm", ["base", "real2"])
def test_base_and_real2_draw_exactly_as_kcomposer(arm):
    clips, tokens = composer_data()
    st = stats_from_clips(clips, ["b", "c", "d"])
    comp = YComposer(clips, tokens, 600, 3, arm=arm, poor_words=["a"], stats=st)
    kc = KComposer(clips, tokens, 600, 3)
    for i in range(25):
        x, t, k, r = comp.example_counted(i)
        x2, t2, k2, r2 = kc.example_counted(i)
        assert np.array_equal(x, x2) and t == t2 and k == "real:" + k2 and r == r2


def test_composer_refusals():
    clips, tokens = composer_data()
    st = stats_from_clips(clips, ["b", "c", "d"])
    with pytest.raises(ForbiddenClipError):
        YComposer(clips, tokens, 600, 0, forbidden_keys={key_of("a", "Person_002")}, arm="path", poor_words=["a"], stats=st)
    with pytest.raises(ForbiddenClipError):                                 # statistics that hold a poor word
        YComposer(clips, tokens, 600, 0, arm="path", poor_words=["b"], stats=st)
    with pytest.raises(ValueError):
        YComposer(clips, tokens, 600, 0, arm="path", poor_words=["a"], stats=None)
    with pytest.raises(ValueError):
        YComposer(clips, tokens, 600, 0, arm="pathx", poor_words=["a"], stats=st)
    comp = YComposer(clips, tokens, 600, 0, arm="path", poor_words=["a"], stats=st)
    rng = np.random.default_rng(0)
    for _ in range(20):
        c, info = comp.made_up(clips["a"][0], rng)
        assert info["donor"] != "Person_002" and info["donor"] in st.persons and info["word"] in ("b", "c", "d")
        assert -0.6 <= info["a"] <= 0.6 and c.key == clips["a"][0].key and len(c.seq) == len(clips["a"][0].seq)


def test_rank_hand_made():
    s = np.array([0.1, 0.5, 0.5, -1.0, 0.3])
    assert [rank_of(s, i) for i in range(5)] == [4, 1, 2, 5, 3]


# ------------------------------------------------------------------ the scorer
def write_run(d: Path, poor_right: int, rich_right: int, n: int = 20):
    d.mkdir(parents=True)
    (d / "settings.json").write_text(json.dumps({"stage": "Y", "data": {"training_clips": 1}}), encoding="utf-8")
    rows = [{"id": f"p{i}", "kind": "poor", "rank": 1 if i < poor_right else 4, "ref": "w"} for i in range(n)]
    rows += [{"id": f"r{i}", "kind": "rich", "rank": 1 if i < rich_right else 9, "ref": "w"} for i in range(n)]
    (d / "decoded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "done.json").write_text("{}", encoding="utf-8")


def test_scorer_withholds_missing_runs_and_reads(tmp_path):
    import y_score_runs as YS
    poor = {"base": 10, "offset": 10, "shift": 9, "path": 16, "warp": 10, "all": 16, "noise": 15, "real2": 18}
    rich = {a: (14 if a == "all" else 18) for a in ARMS}
    runs = tmp_path / "runs"
    for arm in ARMS:
        for c in CUTS:
            for s in SEEDS:
                if (arm, c, s) == ("noise", "B", 2):
                    continue
                write_run(runs / run_name(arm, c, s, 3000), poor[arm], rich[arm])
    res = YS.score(runs)
    assert res["missing_runs"] == ["Y1_noise_cB_s2_3000"] and res["n_runs_found_done"] == 47
    assert res["means"]["noise"]["poor_top1_pct"] is None and res["means"]["noise"]["runs_found"] == 5
    assert res["vs_base"]["noise"]["reading"] is None and res["noise_vs_path"]["diff_poor_top1"] is None
    assert res["noise_vs_path"]["paired_diff_poor_top1"]["B_s2"] is None
    assert res["noise_vs_path"]["paired_diff_poor_top1"]["A_s0"] == pytest.approx(-5.0)
    assert res["vs_base"]["path"]["reading"] == "helps" and res["vs_base"]["path"]["diff_poor_top1"] == pytest.approx(30)
    assert "withheld" in YS.markdown(res) and "Y1_noise_cB_s2_3000" in YS.markdown(res)
    write_run(runs / run_name("noise", "B", 2, 3000), poor["noise"], rich["noise"])
    res = YS.score(runs)
    vb = res["vs_base"]
    assert res["missing_runs"] == [] and res["ceiling"]["real2_minus_base_poor_top1"] == pytest.approx(40.0)
    assert res["ceiling"]["can_tell"] is True
    assert vb["offset"]["reading"] == "no difference" and vb["shift"]["reading"] == "hurts"
    assert vb["path"]["share_of_real2_gain"] == pytest.approx(0.75) and vb["real2"]["share_of_real2_gain"] is None
    assert vb["all"]["rich"] == "rich words fall by 3 points or more" and vb["path"]["rich"].startswith("no fall")
    nv = res["noise_vs_path"]
    assert nv["diff_poor_top1"] == pytest.approx(-5.0) and nv["reading"] == "path above noise"
    assert nv["note"] == "real differences between people beat random ones of the same size"
    assert res["passing_arms"] == ["path", "all", "noise"]
