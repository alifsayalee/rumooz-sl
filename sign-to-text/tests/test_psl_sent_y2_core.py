"""Stage Y2 (PSL_SENTENCE_PLAN.md, Addendum 49): the run table (36 + 2), the driver's constants and kernel folders, the new
arms on hand-made clips (strength 1 and share 0.5 = stage Y's `path` exactly, strength scales every borrowed difference,
the share keeps the coins, mix draws its own donors, path_noise = path + half of noise), the Y2.2 composer (coin 0 =
k_data.KComposer exactly, i.e. X1_p0_HFAD3's examples; a signer without statistics gets the donor's offset without
"minus his own"), the poor / rich words and counts, the real Y2.2 counts from the pack columns (when the packs are here),
the code archive and the scorer (withholding when runs or base lines are missing). No torch."""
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

from rumooz_ml.psl_sent.b_data import ForbiddenClipError  # noqa: E402
from rumooz_ml.psl_sent.features import LHAND, RHAND, PointSeq, Prepared  # noqa: E402
from rumooz_ml.psl_sent.k_data import KComposer  # noqa: E402
from rumooz_ml.psl_sent.pack import Clip  # noqa: E402
from rumooz_ml.psl_sent.y_data import (CH_LSHAPE, CH_LWRIST, CH_RWRIST, CUTS, N_CH, SEEDS, YComposer,  # noqa: E402
                                       YStats, made_up_seq, noise_const, noise_shape, sign_range, stats_from_clips)
from rumooz_ml.psl_sent.y2_data import (N_RUNS, N_RUNS_Y21, N_RUNS_Y22, X_BASE_RUN, Y21_ARMS, Y21_SPEC,  # noqa: E402
                                        Y22_ARMS, Y2Composer, Y22Composer, all_runs, borrowed_parts, check_spec,
                                        made_up_counts, made_up_points, person_map, run_name, run_seed, y1_name,
                                        y22_counts, y22_stats, y22_words)

POINTS = ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
EXTRA = ROOT / "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"
need_packs = pytest.mark.skipif(not (POINTS.exists() and EXTRA.exists()), reason="the stage-B / extra packs are not here")


# ------------------------------------------------------------------ the run table
def test_the_38_runs():
    runs = all_runs()
    names = [run_name(*r) for r in runs]
    assert len(runs) == N_RUNS == 38 and len(set(names)) == 38 and N_RUNS_Y21 == 36 and N_RUNS_Y22 == 2
    y21 = [r for r in runs if r[0] == "y21"]
    assert {(r[1], r[2], r[3]) for r in y21} == {(a, c, s) for a in Y21_ARMS for c in CUTS for s in SEEDS}
    assert all(r[4] == 3000 for r in y21) and runs[0] == ("y21", "path_s05", "A", 0, 3000)
    assert names[:6] == [f"Y2_{a}_cA_s0_3000" for a in Y21_ARMS]
    assert names[-2:] == ["Y2_big_path_HFAD3_27658", "Y2_big_noise_HFAD3_27658"]
    assert "Y2_path_noise_cB_s2_3000" in names and "Y2_mix_cB_s1_3000" in names
    for r in runs:
        check_spec(r[0], r[1], r[2], r[3])
        assert run_seed(*r[:4]) == (r[3] if r[0] == "y21" else 0)
    assert len(all_runs(part="y21")) == 36 and len(all_runs(part="y22")) == 2
    assert y1_name("base", "B", 2) == "Y1_base_cB_s2_3000" and X_BASE_RUN == "X1_p0_HFAD3_27658"
    assert set(Y21_ARMS) == set(Y21_SPEC) and Y22_ARMS == ("path", "noise")


@pytest.mark.parametrize("bad", ["y21:path:A:0:3000", "y21:mix:C:0:3000", "y21:mix:A:3:3000", "y21:mix:A:0",
                                 "y22:all:27658", "y22:path:A:27658", "y23:path:3000", "y21:path_s05:a:1:3000",
                                 "y22:noise:0"])
def test_check_spec_refuses(bad):
    import y2_run_grid as G
    with pytest.raises(ValueError):
        G.parse_item(bad)


def test_parse_item():
    import y2_run_grid as G
    assert G.parse_item("y21:mix:B:2:3000") == ("y21", "mix", "B", 2, 3000)
    assert G.parse_item("y22:noise:27658") == ("y22", "noise", None, None, 27658)


def driver_constants():
    src = (ROOT / "scripts/psl_sent/y2_kaggle_driver.py").read_text(encoding="utf-8")
    vals = {t.id: n.value for n in ast.parse(src).body if isinstance(n, ast.Assign) for t in n.targets
            if isinstance(t, ast.Name)}
    return src, vals


def test_rehearsal_runs_cover_every_path():
    import y2_pack as P
    src, vals = driver_constants()
    assert ast.literal_eval(vals["REHEARSAL"]) is False and ast.literal_eval(vals["RUNS"]) is None
    assert ast.literal_eval(vals["PART"]) is None
    items = ast.literal_eval(vals["REHEARSAL_RUNS"])
    y21 = [i.split(":") for i in items if i.startswith("y21:")]
    y22 = [i.split(":") for i in items if i.startswith("y22:")]
    assert {f[1] for f in y21} == set(Y21_ARMS) and len(y21) == 6
    assert {f[2] for f in y21} == set(CUTS) and {int(f[3]) for f in y21} == set(SEEDS)
    assert {f[1] for f in y22} == set(Y22_ARMS) and len(y22) == 2
    assert ast.literal_eval(vals["STEPS"]) == {"y21": 3000, "y22": 27658}
    assert ast.literal_eval(vals["N_RUNS"]) == {"y21": 36, "y22": 2}
    assert "REHEARSAL_STEPS, REHEARSAL_BATCH, REHEARSAL_TEST_CLIPS_Y21, REHEARSAL_TEST_CLIPS_Y22 = 20, 8," in src
    assert src.count(P.REHEARSAL_LINE) == 1 and src.count(P.PART_LINE) == 1


def sha_constants(rel: str) -> dict:
    """The SHA-256 constants of a driver (parsed, not run); tuple assignments unpacked."""
    out = {}
    for n in ast.parse((ROOT / rel).read_text(encoding="utf-8")).body:
        if not isinstance(n, ast.Assign):
            continue
        for t in n.targets:
            if isinstance(t, ast.Name) and t.id.endswith("SHA256"):
                out[t.id] = ast.literal_eval(n.value)
            elif isinstance(t, ast.Tuple) and isinstance(n.value, ast.Tuple):
                for e, v in zip(t.elts, n.value.elts):
                    if isinstance(e, ast.Name) and e.id.endswith("SHA256"):
                        out[e.id] = ast.literal_eval(v)
    return out


def test_driver_input_hashes_equal_the_frozen_drivers():
    y2 = sha_constants("scripts/psl_sent/y2_kaggle_driver.py")
    x = sha_constants("scripts/psl_sent/x_kaggle_driver.py")
    y = sha_constants("scripts/psl_sent/y_kaggle_driver.py")
    assert y2["C1_MODEL_SHA256"] == y["C1_MODEL_SHA256"] and y2["P0_MODEL_SHA256"] == x["P0_MODEL_SHA256"]
    assert y2["E_PACK_SHA256"] == x["E_PACK_SHA256"] == y["E_PACK_SHA256"]
    assert y2["B_PACK_SHA256"] == x["B_PACK_SHA256"]


def test_kaggle_folders_differ_from_the_driver_only_in_their_constants():
    import y2_pack as P
    base = ROOT / "kaggle_upload/psl_sent_y2"
    if not (base / "kernel_y2_cpu").exists():
        pytest.skip("kaggle folders not made")
    drv = (ROOT / "scripts/psl_sent/y2_kaggle_driver.py").read_text(encoding="utf-8")
    want_ids = {"kernel_y2_cpu": "rumooz-psl-sent-y2-cpu", "kernel_y2a_gpu": "rumooz-psl-sent-y2a",
                "kernel_y2b_gpu": "rumooz-psl-sent-y2b"}
    for folder, name, rehearsal, part, gpu, sources in P.KERNELS:
        kd = base / folder
        assert (kd / "driver.py").read_text(encoding="utf-8") == P.driver_text(drv, rehearsal, part)
        meta = json.loads((kd / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["id"] == f"alifsayali/{want_ids[folder]}" and meta["is_private"] is True
        assert meta["enable_internet"] is False and meta["kernel_type"] == "script" and meta["enable_gpu"] is gpu
        assert "alifsayali/rumooz-psl-sent-y2-data" in meta["dataset_sources"]
    srcs = {f: json.loads((base / f / "kernel-metadata.json").read_text(encoding="utf-8"))["dataset_sources"]
            for f in want_ids}
    assert "alifsayali/rumooz-psl-sent-w-data" in srcs["kernel_y2a_gpu"] and "alifsayali/rumooz-psl-sent-x-data" in srcs["kernel_y2b_gpu"]
    assert set(srcs["kernel_y2a_gpu"]) | set(srcs["kernel_y2b_gpu"]) <= set(srcs["kernel_y2_cpu"])
    ds = json.loads((base / "dataset/dataset-metadata.json").read_text(encoding="utf-8"))
    assert ds["id"] == "alifsayali/rumooz-psl-sent-y2-data" and ds["licenses"] == [{"name": "other"}]
    assert (base / "dataset/psl_sent_y2_code.bin").read_bytes() == (base / "psl_sent_y2_code.bin").read_bytes()


def test_code_archive_collects_the_frozen_files():
    import y2_pack as P
    files, origin, problems = P.collect()
    assert problems == []
    assert all(n in files for n in P.NEEDED + P.Y2_FILES)
    assert "y_manifest.json" not in files and "x_manifest.json" not in files
    for n, src in origin.items():
        if src != "stage Y2 (new)":
            assert files[n] == (ROOT / n).read_bytes()


# ------------------------------------------------------------------ hand-made clips
def hand_points(t: int, wrist: tuple, scale: float = 0.2) -> np.ndarray:
    ang = np.linspace(0, np.pi, 20)
    pts = np.zeros((21, 2))
    pts[1:, 0] = scale * np.cos(ang) * np.linspace(0.5, 1.0, 20)
    pts[1:, 1] = -scale * np.sin(ang) * np.linspace(0.5, 1.0, 20)
    return np.repeat((pts + np.array(wrist))[None], t, axis=0)


def make_clip(key: str, t: int = 30, body_x: float = 0.0, cut=(5, 24), seed: int | None = None) -> Clip:
    xy = np.zeros((t, 49, 2), np.float32)
    body = np.array([[0, -1], [0.5, 0], [-0.5, 0], [0.7, 0.6], [-0.7, 0.6], [0.6, 1.1], [-0.6, 1.1]], np.float32)
    xy[:, 0:7] = body[None]
    xy[:, 0, 0] += body_x
    xy[:, LHAND] = hand_points(t, (0.6, 1.1))
    xy[:, RHAND] = hand_points(t, (-0.6, 1.1))
    if seed is not None:
        xy += np.random.default_rng(seed).normal(0, 0.03, size=xy.shape).astype(np.float32)
    found = np.ones((t, 49), bool)
    return Clip(key, key.split("/")[-1], key.split("/")[1], Prepared(PointSeq(xy, found), np.arange(t) / 25.0, "ok"),
                cut[0], cut[1], True)


def key_of(word: str, person: str, i: int = 1) -> str:
    return f"w34/{word}/{person}_sample_{i:02d}"


PERSONS = ("Person_002", "Person_003", "Person_004", "Person_005")


def composer_data():
    """Two poor words (one signer each) and four rich words of four signers (offsets differ by person)."""
    clips = {"a": [make_clip(key_of("a", "Person_002"), seed=1), make_clip(key_of("a", "Person_002", 2), seed=2)],
             "e": [make_clip(key_of("e", "Person_003"), seed=3)]}
    for j, w in enumerate(("b", "c", "d", "f")):
        clips[w] = [make_clip(key_of(w, p), body_x=0.05 * i - 0.02 * j, seed=10 * (j + 1) + i)
                    for i, p in enumerate(PERSONS)]
    return clips, ["a", "b", "c", "d", "e", "f"]


@pytest.fixture(scope="module")
def data():
    clips, tokens = composer_data()
    st = stats_from_clips(clips, ["b", "c", "d", "f"])
    assert st.persons == list(PERSONS)
    return clips, tokens, st


def stats_by_hand(offsets: dict, shift: dict, shape: dict, sizes=0.05) -> YStats:
    persons = sorted(offsets)
    return YStats(["r", "q"], persons, {p: ["q", "r"] for p in persons}, offsets, shift, shape,
                  {k: np.full((N_CH, 2), sizes) for k in ("swap", "shift", "shape")})


def hand_stats() -> YStats:
    rng = np.random.default_rng(5)
    offs = {p: rng.normal(0, 0.05, (N_CH, 2)) for p in ("P1", "P2", "P3")}
    offs["P2"][CH_RWRIST] = np.nan                                         # an unknown part of a donor
    shift = {(w, p): rng.normal(0, 0.05, (N_CH, 2)) for w in ("q", "r") for p in offs}
    shape = {(w, p): rng.normal(0, 0.05, (32, N_CH, 2)) for w in ("q", "r") for p in offs}
    shape[("r", "P3")][3:9, CH_LSHAPE] = np.nan
    return stats_by_hand(offs, shift, shape)


# ------------------------------------------------------------------ the borrowed differences
def test_strength_one_is_stage_y_path_exactly():
    c = make_clip(key_of("p", "P1"), t=40, cut=(8, 31), seed=4)
    st = hand_stats()
    for s0, d, w in (("P1", "P2", "r"), ("P1", "P3", "r"), ("P2", "P3", "q"), ("P9", "P1", "q")):
        const, shape = borrowed_parts(st, s0, d, d, w, d, w)
        got = made_up_points(c.seq, 8, 31, const, shape, 1.0)
        want = made_up_seq(c.seq, 8, 31, "path", st, s0, d, w, 0.0)
        assert np.array_equal(got.xy, want.xy) and np.array_equal(got.found, want.found)


def test_strength_scales_every_borrowed_difference():
    c = make_clip(key_of("p", "P1"), t=40, cut=(8, 31), seed=4)
    st = hand_stats()
    const, shape = borrowed_parts(st, "P1", "P3", "P3", "r", "P3", "r")
    x0 = c.seq.xy.astype(np.float64)
    d1 = made_up_points(c.seq, 8, 31, const, shape, 1.0).xy - x0
    for s in (0.5, 2.0):
        ds = made_up_points(c.seq, 8, 31, const, shape, s).xy - x0
        assert np.allclose(ds, s * d1, atol=2e-5)                          # body, wrists and hand shapes alike
    assert np.abs(d1).max() > 0.01


def test_donor_without_a_part_and_signer_without_statistics():
    st = hand_stats()
    c0, _ = borrowed_parts(st, "P1", "P2", "P2", "r", "P2", "r")
    assert np.allclose(c0[CH_RWRIST], st.shift[("r", "P2")][CH_RWRIST])    # unknown donor offset: only the shift
    # stage Y (Y2.1): no offset term for a signer without statistics; Y2.2: the donor's offset without "minus his own"
    cz, _ = borrowed_parts(st, "psl_dict", "P1", "P1", "q", "P1", "q", own_missing="zero")
    cd, sd = borrowed_parts(st, "psl_dict", "P1", "P1", "q", "P1", "q", own_missing="donor")
    assert np.allclose(cz, st.shift[("q", "P1")]) and np.allclose(cd, st.offset["P1"] + st.shift[("q", "P1")])
    assert sd is st.shape[("q", "P1")]
    cw, _ = borrowed_parts(st, "P3", "P1", "P1", "q", "P1", "q", own_missing="donor")   # with statistics: stage Y
    assert np.allclose(cw, st.offset["P1"] - st.offset["P3"] + st.shift[("q", "P1")])


# ------------------------------------------------------------------ the Y2.1 composer
@pytest.mark.parametrize("arm", ["path_s05", "path_s20", "path_q25", "path_q75"])
def test_y2_composer_at_strength_one_and_share_half_is_stage_y_path(data, arm):
    clips, tokens, st = data
    yc = YComposer(clips, tokens, 600, 3, arm="path", poor_words=["a", "e"], stats=st)
    y2 = Y2Composer(clips, tokens, 600, 3, y2_arm=arm, poor_words=["a", "e"], stats=st, scale=1.0, share=0.5)
    made = 0
    for i in range(300):
        x1, t1, k1, r1 = yc.example_counted(i)
        x2, t2, k2, r2 = y2.example_counted(i)
        assert np.array_equal(x1, x2) and t1 == t2 and r1 == r2
        assert k2 == (k1 if k1.startswith("real:") else arm + k1[len("path"):])
        made += not k1.startswith("real:")
    assert made > 20


def test_share_keeps_the_coins_and_strength_keeps_the_donors(data):
    clips, tokens, st = data
    comps = {a: Y2Composer(clips, tokens, 600, 1, y2_arm=a, poor_words=["a", "e"], stats=st)
             for a in ("path_q25", "path_q75", "path_s05", "path_s20")}
    path = YComposer(clips, tokens, 600, 1, arm="path", poor_words=["a", "e"], stats=st)
    made = {a: set() for a in list(comps) + ["path"]}
    poor_seen = 0
    for i in range(600):
        xp, tp, kp, _ = path.example_counted(i)
        poor_seen += tp[0] in ("a", "e")
        if not kp.startswith("real:"):
            made["path"].add(i)
        for a, c in comps.items():
            x, t, k, _ = c.example_counted(i)
            assert t == tp                                                  # the same word in every arm
            if not k.startswith("real:"):
                made[a].add(i)
                if a == "path_q25":
                    assert np.array_equal(x, xp)                            # q25's made-up examples = path's
    assert made["path_q25"] <= made["path"] <= made["path_q75"]
    assert made["path_s05"] == made["path"] == made["path_s20"]
    n = poor_seen
    assert 0.15 < len(made["path_q25"]) / n < 0.35 and 0.65 < len(made["path_q75"]) / n < 0.85
    # path_s05 / path_s20: the same donor, word and a as stage Y's path for the same generator; half / double change
    c = clips["a"][0]
    for k in range(10):
        _, i_p = path.made_up(c, np.random.default_rng(k))
        for a, s in (("path_s05", 0.5), ("path_s20", 2.0)):
            out, i_s = comps[a].made_up(c, np.random.default_rng(k))
            assert (i_s["donor"], i_s["word"], i_s["a"]) == (i_p["donor"], i_p["word"], i_p["a"])
            ref, _ = path.made_up(c, np.random.default_rng(k))
            x0 = c.seq.xy.astype(np.float64)
            assert np.allclose(out.seq.xy - x0, s * (ref.seq.xy - x0), atol=2e-5)


def test_mix_draws_its_own_donors(data):
    clips, tokens, st = data
    mix = Y2Composer(clips, tokens, 600, 0, y2_arm="mix", poor_words=["a", "e"], stats=st)
    path = YComposer(clips, tokens, 600, 0, arm="path", poor_words=["a", "e"], stats=st)
    c = clips["a"][0]
    a, b = sign_range(c)
    differ = 0
    for k in range(40):
        out, info = mix.made_up(c, np.random.default_rng(k))
        _, ip = path.made_up(c, np.random.default_rng(k))
        assert (info["shape_donor"], info["shape_word"], info["a"]) == (ip["donor"], ip["word"], ip["a"])
        rng = np.random.default_rng(k)
        ds = [p for p in st.persons if p != "Person_002"]
        d = ds[int(rng.integers(len(ds)))]
        w = st.donor_words[d][int(rng.integers(len(st.donor_words[d])))]
        rng.uniform(-0.6, 0.6)
        d_sh = ds[int(rng.integers(len(ds)))]
        w_sh = st.donor_words[d_sh][int(rng.integers(len(st.donor_words[d_sh])))]
        d_off = ds[int(rng.integers(len(ds)))]
        assert (info["shift_donor"], info["shift_word"], info["offset_donor"]) == (d_sh, w_sh, d_off)
        const, shape = borrowed_parts(st, "Person_002", d_off, d_sh, w_sh, d, w)
        assert np.array_equal(out.seq.xy, made_up_points(c.seq, a, b, const, shape).xy)
        assert "Person_002" not in (d, d_sh, d_off)
        differ += len({d, d_sh, d_off}) > 1
    assert differ > 20                                                     # mostly different people per part


def test_path_noise_is_path_plus_half_of_noise(data):
    clips, tokens, st = data
    pn = Y2Composer(clips, tokens, 600, 0, y2_arm="path_noise", poor_words=["a", "e"], stats=st)
    path = YComposer(clips, tokens, 600, 0, arm="path", poor_words=["a", "e"], stats=st)
    noise = YComposer(clips, tokens, 600, 0, arm="noise", poor_words=["a", "e"], stats=st)
    c = clips["e"][0]
    x0 = c.seq.xy.astype(np.float64)
    for k in range(8):
        o_pn, i_pn = pn.made_up(c, np.random.default_rng(k))
        o_p, _ = path.made_up(c, np.random.default_rng(k))
        o_n, i_n = noise.made_up(c, np.random.default_rng(k))           # the same noise numbers for the same generator
        assert i_pn["donor"] == i_n["donor"]
        assert np.allclose(o_pn.seq.xy - x0, (o_p.seq.xy - x0) + 0.5 * (o_n.seq.xy - x0), atol=3e-5)
    rng = np.random.default_rng(0)
    assert noise_const(rng, st.sizes).shape == (N_CH, 2) and noise_shape(rng, st.sizes).shape == (32, N_CH, 2)


def test_y2_composer_refusals(data):
    clips, tokens, st = data
    with pytest.raises(ValueError):
        Y2Composer(clips, tokens, 600, 0, y2_arm="path", poor_words=["a"], stats=st)       # a round-1 arm
    with pytest.raises(ForbiddenClipError):
        Y2Composer(clips, tokens, 600, 0, y2_arm="mix", poor_words=["b"], stats=st)        # statistics hold a poor word
    with pytest.raises(ValueError):
        Y2Composer(clips, tokens, 600, 0, y2_arm="mix", poor_words=["a"], stats=None)


# ------------------------------------------------------------------ the Y2.2 composer
def big_data():
    """Dictionary-like person names: the poor words are psl_dict's (keys that person_of_key cannot read)."""
    clips, tokens = composer_data()
    pm = {}
    big = {}
    for w, cl in clips.items():
        out = []
        for c in cl:
            if w in ("a", "e"):
                k = f"psl/{w}/dictclip_{len(out)}"
                c = Clip(k, "psl_dict", w, c.prepared, c.cut_start, c.cut_end, c.cut_ok)
                pm[k] = "psl_dict"
            else:
                pm[c.key] = c.key.rsplit("/", 1)[-1].split("_sample")[0]
            out.append(c)
        big[w] = out
    return big, tokens, pm


@pytest.mark.parametrize("arm", Y22_ARMS)
def test_y22_coin_zero_is_x1_hfad3s_composer_exactly(arm):
    clips, tokens, pm = big_data()
    st = stats_from_clips(clips, ["b", "c", "d", "f"], person_of=pm.__getitem__)
    kc = KComposer(clips, tokens, 600, 0)
    y0 = Y22Composer(clips, tokens, 600, 0, arm=arm, poor_words=["a", "e"], stats=st, person_of=pm.__getitem__, share=0.0)
    yh = Y22Composer(clips, tokens, 600, 0, arm=arm, poor_words=["a", "e"], stats=st, person_of=pm.__getitem__)
    kinds = {}
    for i in range(300):
        x, t, k, r = kc.example_counted(i)
        x0, t0, k0, r0 = y0.example_counted(i)
        assert np.array_equal(x, x0) and t == t0 and k == k0 and r == r0          # coin 0: KComposer's examples
        xh, th, kh, rh = yh.example_counted(i)
        assert th == t                                                          # the same word in every example
        if ":" not in kh:
            assert np.array_equal(xh, x) and kh == k                            # a real example: X's example
        else:
            assert kh.split(":", 1)[1] == k and xh.shape == x.shape             # only the points differ
            assert not np.array_equal(xh, x)
        kinds[kh] = kinds.get(kh, 0) + 1
    mc = made_up_counts(kinds, arm)
    assert mc["examples"] == 300 and 20 < mc["made_up_examples"] < 120
    # psl_dict signs no rich word in this hand-made case: every made-up example is of a signer without statistics
    assert mc["made_up_examples_signer_without_statistics"] == mc["made_up_examples"]


def test_y22_signer_without_statistics_gets_the_donor_offset():
    clips, tokens, pm = big_data()
    st = stats_from_clips(clips, ["b", "c", "d", "f"], person_of=pm.__getitem__)
    assert "psl_dict" not in st.persons                                         # psl_dict signs no rich word here
    comp = Y22Composer(clips, tokens, 600, 0, arm="path", poor_words=["a", "e"], stats=st, person_of=pm.__getitem__)
    c = clips["a"][0]
    a, b = sign_range(c)
    for k in range(6):
        out, info = comp.made_up(c, np.random.default_rng(k))
        assert info["s0_has_statistics"] is False and info["donor"] in st.persons
        d, w = info["donor"], info["word"]
        want = made_up_points(c.seq, a, b, np.nan_to_num(st.offset[d]) + np.nan_to_num(st.shift[(w, d)]), st.shape[(w, d)])
        assert np.allclose(out.seq.xy, want.xy, atol=1e-6)
        stage_y = made_up_seq(c.seq, a, b, "path", st, "psl_dict", d, w, 0.0)    # stage Y: no offset term at all
        assert not np.allclose(out.seq.xy, stage_y.xy)
    kinds = {}
    for i in range(300):
        k = comp.example_counted(i)[2]
        kinds[k] = kinds.get(k, 0) + 1
    mc = made_up_counts(kinds, "path")
    assert mc["made_up_examples"] > 20 and mc["made_up_examples_signer_without_statistics"] == mc["made_up_examples"]
    # a signer WITH statistics: exactly stage Y's made_up_seq
    st2 = stats_from_clips({**clips, "b": clips["b"] + [Clip("psl/b/x", "psl_dict", "b", clips["b"][0].prepared, 5, 24, True)],
                            "c": clips["c"] + [Clip("psl/c/x", "psl_dict", "c", clips["c"][1].prepared, 5, 24, True)],
                            "d": clips["d"] + [Clip("psl/d/x", "psl_dict", "d", clips["d"][2].prepared, 5, 24, True)]},
                           ["b", "c", "d", "f"], person_of={**pm, "psl/b/x": "psl_dict", "psl/c/x": "psl_dict",
                                                            "psl/d/x": "psl_dict"}.__getitem__)
    assert "psl_dict" in st2.persons
    comp2 = Y22Composer(clips, tokens, 600, 0, arm="path", poor_words=["a", "e"], stats=st2, person_of=pm.__getitem__)
    for k in range(6):
        out, info = comp2.made_up(c, np.random.default_rng(k))
        assert info["s0_has_statistics"] is True and info["donor"] != "psl_dict"
        assert np.array_equal(out.seq.xy, made_up_seq(c.seq, a, b, "path", st2, "psl_dict", info["donor"],
                                                      info["word"], info["a"]).xy)


def test_y22_refusals():
    clips, tokens, pm = big_data()
    st = stats_from_clips(clips, ["b", "c", "d", "f"], person_of=pm.__getitem__)
    with pytest.raises(ValueError):
        Y22Composer(clips, tokens, 600, 0, arm="shift", poor_words=["a"], stats=st, person_of=pm.__getitem__)
    with pytest.raises(ForbiddenClipError):
        Y22Composer(clips, tokens, 600, 0, arm="path", poor_words=["b"], stats=st, person_of=pm.__getitem__)
    bad = YStats(st.words, list(st.persons) + ["person205"], st.donor_words, st.offset, st.shift, st.shape, st.sizes)
    with pytest.raises(ForbiddenClipError):
        Y22Composer(clips, tokens, 600, 0, arm="path", poor_words=["a"], stats=bad, person_of=pm.__getitem__)


def test_y22_words_counts_and_person_map():
    people = {"x": 1, "y": 1, "z": 2, "r1": 8, "r2": 9, "r3": 12, "q": 7}
    assert y22_words(people) == (["x", "y"], ["r1", "r2", "r3"])
    train = [{"key": f"k{i}", "token": t, "person": p, "source": s} for i, (t, p, s) in enumerate(
        [("x", "psl_dict", "dict"), ("y", "psl_dict", "dict"), ("y", "psl_dict", "dict"), ("z", "Person_002", "w34"),
         ("r1", "psl_dict", "dict"), ("r2", "psl_dict", "dict"), ("r1", "Person_002", "w34"),
         ("r2", "Person_002", "w34"), ("r3", "Person_002", "w34"), ("r1", "Person_003", "w34")])]
    c = y22_counts({"people": people, "train": train})
    assert c["poor_words"] == 2 and c["rich_words"] == 3 and c["poor_word_training_clips"] == 3
    assert c["signers_with_statistics"] == 1 and c["signers_with_statistics_list"] == ["Person_002"]
    assert c["dict_signer_has_statistics"] is False and c["dict_signer_rich_words"] == 2
    assert c["poor_word_clips_signer_without_statistics"] == 3 and c["poor_words_signer_without_statistics"] == 2
    assert person_map({"train": train})["k0"] == "psl_dict"
    with pytest.raises(ValueError):
        person_map({"train": train + [{"key": "kk", "token": "x", "person": "Person_002", "source": "dict"}]})


def test_y22_stats_keeps_person_014_out():
    """A signer named in Y22_NO_STATS gives no statistics and enters no word mean; without him y22_stats is
    stats_from_clips; y22_counts leaves him out too."""
    clips, _ = composer_data()
    rich = ["b", "c", "d", "f"]
    plain = stats_from_clips(clips, rich)
    same = y22_stats(clips, rich)
    assert same.persons == plain.persons == list(PERSONS)
    for k in plain.shape:
        assert np.array_equal(same.shape[k], plain.shape[k], equal_nan=True)
    extra = {w: list(cs) for w, cs in clips.items()}
    for j, w in enumerate(rich):
        extra[w].append(make_clip(key_of(w, "Person_014"), body_x=3.0, seed=90 + j))     # far away from the others
    st = y22_stats(extra, rich)
    assert st.persons == list(PERSONS)
    for p in PERSONS:
        assert np.array_equal(st.offset[p], plain.offset[p], equal_nan=True)            # he moved no word mean
    assert "Person_014" in stats_from_clips(extra, rich).persons                         # stage Y's function would take him
    assert len(extra["b"]) == len(clips["b"]) + 1                                        # his clips are still there
    train = [{"key": f"k{i}", "token": t, "person": p, "source": "w34"} for i, (t, p) in enumerate(
        [(w, p) for w in ("r1", "r2", "r3") for p in ("Person_002", "Person_014")])]
    c = y22_counts({"people": {"r1": 8, "r2": 8, "r3": 8}, "train": train})
    assert c["signers_with_statistics_list"] == ["Person_002"]
    assert c["kept_out_of_statistics_by_name"] == {"Person_014": 3}


@need_packs
def test_y22_real_counts_equal_x1_p0_hfad3():
    import y2_pack as P
    plan, tests = P.y22_plan_from_columns()
    assert len(plan["train"]) == 15276                                     # X1_p0_HFAD3's training clips (Addendum 38)
    src = {}
    for r in plan["train"]:
        src[r["source"]] = src.get(r["source"], 0) + 1
    assert src == {"dict": 12042, "w34": 3234} and len(plan["people"]) == 6116
    person_map(plan)
    c = y22_counts(plan)
    assert (c["poor_words"], c["rich_words"]) == (6035, 79)
    assert c["signers_with_statistics"] == 25 and c["dict_signer_has_statistics"] is True
    assert "Person_014" not in c["signers_with_statistics_list"]           # upside down in the pack (Addendum 50)
    assert c["kept_out_of_statistics_by_name"] == {"Person_014": 3}
    assert c["poor_word_clips_by_signer"] == {"psl_dict": 11915} and c["poor_word_clips_signer_without_statistics"] == 0
    one = [it for it in tests["heldout"] if plan["people"].get(it["ref"], 0) == 1]
    assert len(one) == 1218 and len({it["ref"] for it in one}) == 375
    assert not {r["person"] for r in plan["train"]} & {"hfad_m1", "person205", "person255"}


# ------------------------------------------------------------------ the scorer
def write_y_run(d: Path, stage: str, poor_right: int, rich_right: int, n: int = 20):
    d.mkdir(parents=True)
    (d / "settings.json").write_text(json.dumps({"stage": stage, "data": {"training_clips": 1}}), encoding="utf-8")
    rows = [{"id": f"p{i}", "kind": "poor", "rank": 1 if i < poor_right else 4, "ref": "w"} for i in range(n)]
    rows += [{"id": f"r{i}", "kind": "rich", "rank": 1 if i < rich_right else 9, "ref": "w"} for i in range(n)]
    (d / "decoded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "done.json").write_text("{}", encoding="utf-8")


def write_big_run(d: Path, stage: str, right_1p: int, w34_right: int, name: str, n: int = 30, ids_shift: int = 0):
    d.mkdir(parents=True)
    s = {"stage": stage, "name": name, "held_out": "HFAD3", "y2": {"poor_words": 6035, "made_up_examples": 5}}
    (d / "settings.json").write_text(json.dumps(s), encoding="utf-8")
    rows = []
    for i in range(n):
        sg = ("hfad_m1", "person205", "person255")[i % 3]
        rows.append({"test": "heldout", "id": f"h{i + ids_shift}", "signer": sg, "ref": "w", "rank": 1 if i < right_1p else 7,
                     "n_train_people": 1, "closed_top1": "w", "top10": ["w"]})
        rows.append({"test": "heldout", "id": f"z{i}", "signer": sg, "ref": "v", "rank": 3, "n_train_people": 0,
                     "closed_top1": "v", "top10": ["q"]})
    for i in range(20):
        rows.append({"test": "w34_test", "id": f"w{i}", "signer": "s", "ref": "w", "rank": 1 if i < w34_right else 2,
                     "n_train_people": 9, "closed_top1": "w", "top10": ["w"]})
    (d / "decoded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "done.json").write_text("{}", encoding="utf-8")


def test_scorer_withholds_and_reads(tmp_path):
    import y2_score_runs as S
    yr, r1, r2, xb = tmp_path / "y", tmp_path / "y2a", tmp_path / "y2b", tmp_path / "X1_p0_HFAD3_27658"
    for arm, pr in (("base", 10), ("path", 13), ("real2", 16)):
        for c in CUTS:
            for s in SEEDS:
                write_y_run(yr / y1_name(arm, c, s), "Y", pr, 18)
    poor = {"path_s05": 13, "path_s20": 14, "path_q25": 11, "path_q75": 15, "mix": 13, "path_noise": 9}
    for arm in Y21_ARMS:
        for c in CUTS:
            for s in SEEDS:
                if (arm, c, s) == ("mix", "B", 2):
                    continue
                write_y_run(r1 / run_name("y21", arm, c, s), "Y2", poor[arm], 14 if arm == "path_s20" else 18)
    res = S.score(r1, r2, yr, xb)
    y1 = res["y21"]
    assert y1["missing_runs"] == ["Y2_mix_cB_s2_3000"] and y1["n_runs_found_done"] == 35
    assert y1["arms"]["mix"]["diff_poor_top1_vs_base"] is None and y1["arms"]["mix"]["reading_vs_path"] is None
    assert y1["arms"]["mix"]["paired_diff_poor_top1_vs_path"]["A_s0"] == pytest.approx(0.0)
    a = y1["arms"]
    assert a["path_q75"]["reading_vs_base"] == "helps" and a["path_q75"]["diff_poor_top1_vs_path"] == pytest.approx(10)
    assert a["path_q75"]["reading_vs_path"] == "better than round 1's path"
    assert a["path_noise"]["reading_vs_base"] == "hurts" and a["path_noise"]["reading_vs_path"] == "worse than round 1's path"
    assert a["path_s05"]["reading_vs_base"] == "helps" and a["path_s05"]["reading_vs_path"] == "no difference"
    assert a["path_s05"]["share_of_real2_gain"] == pytest.approx(15 / 30)
    assert a["path_q25"]["reading_vs_base"] == "helps" and a["path_q25"]["reading_vs_path"] == "worse than round 1's path"
    assert a["path_s20"]["rich"] == "rich words fall by 3 points or more"
    assert y1["ceiling"]["real2_minus_base_poor_top1"] == pytest.approx(30)
    # Y2.2: base line missing -> withheld
    y2 = res["y22"]
    assert set(y2["missing_runs"]) == {"X1_p0_HFAD3_27658", "Y2_big_path_HFAD3_27658", "Y2_big_noise_HFAD3_27658"}
    assert y2["vs_base"]["path"]["reading"] is None
    write_big_run(xb, "X", 3, 18, "X1_p0_HFAD3_27658")
    write_big_run(r2 / "Y2_big_path_HFAD3_27658", "Y2", 9, 18, "Y2_big_path_HFAD3_27658")
    write_big_run(r2 / "Y2_big_noise_HFAD3_27658", "Y2", 6, 12, "Y2_big_noise_HFAD3_27658", ids_shift=1)
    y2 = S.score(r1, r2, yr, xb)["y22"]
    assert y2["missing_runs"] == [] and y2["base"]["blocks"]["heldout_1person"]["top1"] == 3
    vp = y2["vs_base"]["path"]
    assert vp["diff_top1_1person"] == pytest.approx(20) and vp["reading"].startswith("made-up signers help")
    assert vp["diff_top1_1person_by_signer"]["hfad_m1"] == pytest.approx(20)
    assert vp["diff_top5_1person"] == pytest.approx(20)                    # rank 1 counts, rank 7 does not
    assert vp["other_tests"]["w34_test"]["reading"] == "no fall of 3 points"
    vn = y2["vs_base"]["noise"]
    assert vn["diff_top1_1person"] is None and any("differ" in p for p in y2["problems"])    # other clips: withheld
    assert vn["other_tests"]["w34_test"]["reading"] == "w34_test falls by 3 points or more"
    assert y2["noise_vs_path"]["diff_top1_1person"] is None
    md = S.markdown(S.score(r1, r2, yr, xb))
    assert "withheld" in md and "Y2_mix_cB_s2_3000" in md and str(tmp_path) not in md
    assert "outside the repository" in md
