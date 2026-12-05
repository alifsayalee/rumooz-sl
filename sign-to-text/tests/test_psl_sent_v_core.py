"""Stage V (PSL_SENTENCE_PLAN.md, Addendum 35): the run table, the seeds, check_spec, that variant B gives exactly stage
W's examples (KComposer), the group / filling pipelines on test clips, the PakSign plan and guard, the vote and the
turned-right / turned-wrong counts, and the scorer (withholding on a missing run, refusing a vote whose members differ).
Tiny and synthetic; the W34 extra pack and the stage-W config are read only when they exist (one small W34 run)."""
from __future__ import annotations

import ast
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))

from rumooz_ml.psl_sent.b_data import ForbiddenClipError  # noqa: E402
from rumooz_ml.psl_sent.features import F_LFLAG, F_RFLAG, PointSeq  # noqa: E402
from rumooz_ml.psl_sent.k_data import KComposer, make_splits, split_parts  # noqa: E402
from rumooz_ml.psl_sent.l_data import LPipeline, training_plan  # noqa: E402
from rumooz_ml.psl_sent.v_data import (N_RUNS, S_FOLDS, VARIANTS, all_runs, check_spec, paksign_plan,  # noqa: E402
                                       pipeline_of, run_name, run_seed, saves_model, turned, variation_of,
                                       vote_members)

EXTRA = ROOT / "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"
SIGNERS = ROOT / "configs/psl_sent/d_signers.json"
WORDS = ROOT / "configs/psl_sent/d_words.csv"
W_CURVE = ROOT / "configs/psl_sent/w_curve.json"


# ------------------------------------------------------------------ the run table
def test_the_77_runs():
    runs = all_runs()
    names = [run_name(*r) for r in runs]
    assert len(runs) == N_RUNS == 77 and len(set(names)) == 77
    for r in runs:
        check_spec(*r[:4])
    n26 = [r for r in runs if r[0] == "w34" and r[2] == "26"]
    n8 = [r for r in runs if r[0] == "w34" and r[2] == "8"]
    pk = [r for r in runs if r[0] == "paksign"]
    assert (len(n26), len(n8), len(pk)) == (11, 21, 45)
    assert sorted(r[1] for r in n26) == sorted(VARIANTS)
    assert {r[3] for r in n8} == {"0", "1", "2"} and all(r[1] not in ("B", "FG1", "FG2", "FG3") for r in n8)
    assert {r[3] for r in pk} == set(S_FOLDS) and all(r[1] not in ("B", "F") for r in pk)
    assert [r for r in runs if saves_model(r[0], r[2])] == n26
    assert "V1_FG1_n26_o0_3000" in names and "V1_S200_n08_o1_3000" in names and "V2_G2_K1_S_P3_3000" in names
    assert all(r[4] == 3000 for r in runs) and all(r[4] == 20 for r in all_runs(20))


def test_seeds():
    assert run_seed("w34", "B", 26, 0) == 0                        # the stage-W run's seed is its order seed
    assert run_seed("w34", "FG2", 26, 0) == 0 and run_seed("w34", "S300", 26, 0) == 300
    assert run_seed("w34", "G1", 8, 2) == 2 and run_seed("w34", "S200", 8, 2) == 202 and run_seed("w34", "F", 8, 1) == 1
    assert run_seed("paksign", "G1", "S", "P1") == 0 and run_seed("paksign", "FG3", "S", "P3") == 2
    assert run_seed("paksign", "S100", "S", "P5") == 104 and run_seed("paksign", "S300", "S", "P2") == 301


@pytest.mark.parametrize("bad", [("w34", "B", 8, 0), ("w34", "FG1", 8, 1), ("w34", "F", 16, 0), ("w34", "F", 26, 1),
                                 ("w34", "G1", 8, 3), ("w34", "L3", 26, 0), ("w34", "G1", "x", 0),
                                 ("paksign", "F", "S", "P1"), ("paksign", "B", "S", "P1"), ("paksign", "G1", "R", "0"),
                                 ("paksign", "G1", "S", "P6"), ("curve", "G1", 26, 0)])
def test_check_spec_refuses(bad):
    import v_run_grid as VG
    with pytest.raises(ValueError):
        check_spec(*bad)
    with pytest.raises(ValueError):
        VG.parse_item(":".join(str(x) for x in bad) + ":3000")


def test_variants_and_votes():
    assert pipeline_of("B") == LPipeline() and variation_of("B") == "k"
    assert pipeline_of("F") == LPipeline(fill=True) and pipeline_of("FG3") == LPipeline(fill=True, group="G3")
    assert pipeline_of("G2") == LPipeline(group="G2") and pipeline_of("S100") == LPipeline()
    assert all(pipeline_of(v).in_dim == 191 and variation_of(v) == "k" for v in VARIANTS)
    assert vote_members("seeds") == ("base", "S100", "S200", "S300")
    assert vote_members("groups") == ("base", "G1", "G2", "G3")
    assert vote_members("filled_groups") == ("F", "FG1", "FG2", "FG3")


def test_rehearsal_runs_cover_every_path():
    import v_run_grid as VG
    src = (ROOT / "scripts/psl_sent/v_kaggle_driver.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    vals = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    runs = [VG.parse_item(f"{r}:20") for r in ast.literal_eval(vals["REHEARSAL_RUNS"])]
    assert ast.literal_eval(vals["REHEARSAL"]) is False
    assert any(saves_model(r[0], r[2]) for r in runs)                               # a saved model
    assert any(r[0] == "w34" and r[2] == "8" and r[1].startswith("G") for r in runs)  # n = 8 group
    assert any(r[0] == "paksign" and r[1].startswith("FG") for r in runs)           # PakSign filled group
    assert any(r[1].startswith("S") for r in runs)                                  # a seed variant
    import v_pack as VP
    assert src.count(VP.REHEARSAL_LINE) == 1


# ------------------------------------------------------------------ the composer: B = stage W's KComposer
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


def test_b_composer_equals_kcomposer():
    import v_train_run as VT
    tokens = ["a", "b", "c"]
    clips = tiny_clips(tokens)
    for seed in (0, 7):
        k = KComposer(clips, tokens, 600, seed)
        b = VT.make_composer(clips, tokens, 600, seed, set(), "B")
        for i in range(12):
            x, y = k.example_counted(i), b.example_counted(i)
            assert x[1:] == y[1:] and np.array_equal(x[0], y[0])
    g = VT.make_composer(tiny_clips(tokens, gap=True), tokens, 600, 0, set(), "FG1")
    for i in range(20):
        f, _, _, _ = g.example_counted(i)
        assert (f[:, F_LFLAG] == 0).all() and (f[:, 14:56] == 0).all()
    assert all(c.seq.found[10:13, 7:28].all() for cl in g.clips.values() for c in cl)   # filled before hiding


@pytest.mark.skipif(not (EXTRA.exists() and W_CURVE.exists()), reason="the W34 extra pack / w_curve.json are not here")
def test_b_on_real_w34_equals_stage_w_and_the_guard():
    """One small stage-W curve run (n = 1, order 0: 61 clips): stage V's w34_training with variant B gives exactly the
    examples of w_train_run.curve_training (KComposer); a test-signer clip in the plan is refused by the pack."""
    import v_train_run as VT
    import w_train_run as WT
    from rumooz_ml.psl_sent.w_data import check_w34_inputs, curve_plan, read_json
    signers, rows, problems = check_w34_inputs(EXTRA, SIGNERS, WORDS)
    assert not problems
    plan = curve_plan(read_json(W_CURVE), rows, 1, 0)
    wa = SimpleNamespace(extra=str(EXTRA), max_len=600)
    kc, _ = WT.curve_training(wa, plan, 0)
    vc, info = VT.w34_training(str(EXTRA), plan, 0, 600, "B")
    assert info["training_clips"] == len(plan["train_ids"])
    for i in range(6):
        x, y = kc.example_counted(i), vc.example_counted(i)
        assert x[1:] == y[1:] and np.array_equal(x[0], y[0])
    t = plan["test_ids"][0]
    bad = dict(plan, train_ids=plan["train_ids"] + [t], target=dict(plan["target"], **{t: plan["test_target"][t]}))
    with pytest.raises(ForbiddenClipError):
        VT.w34_training(str(EXTRA), bad, 0, 600, "G1")


# ------------------------------------------------------------------ test clips through a group / filling pipeline
def test_group_variant_test_features_hide_points():
    rng = np.random.default_rng(1)
    xy = rng.uniform(-1, 1, size=(20, 49, 2)).astype(np.float32)
    found = np.ones((20, 49), dtype=bool)
    found[5:8, 7:28] = False                                       # left hand lost for 3 frames
    xy[~found] = 0.0
    seq = PointSeq(xy, found)
    f1 = pipeline_of("G1").test_features(seq)                      # left hand hidden
    assert (f1[:, 14:56] == 0).all() and (f1[:, 98:140] == 0).all() and (f1[:, F_LFLAG] == 0).all()
    assert (f1[:, F_RFLAG] == 1).all() and (f1[:, 182:189] == 1).all()
    f3 = pipeline_of("G3").test_features(seq)                      # body hidden
    assert (f3[:, 0:14] == 0).all() and (f3[:, 182:189] == 0).all()
    f2 = pipeline_of("FG2").test_features(seq)                     # right hand hidden, the left-hand gap filled
    assert (f2[:, 56:98] == 0).all() and (f2[:, 140:182] == 0).all() and (f2[:, F_RFLAG] == 0).all()
    assert (f2[:, F_LFLAG] == 1).all()
    g2 = pipeline_of("G2").test_features(seq)                      # no filling: the gap stays
    assert (g2[5:8, F_LFLAG] == 0).all() and (g2[5:8, 14:56] == 0).all()
    assert np.array_equal(pipeline_of("B").test_features(seq), pipeline_of("S200").test_features(seq))


# ------------------------------------------------------------------ the PakSign plan and its guard
def synthetic_splits(n_signs=52, reps=2):
    clips = [{"id": f"{p}_S{s}_V{r}", "signer": p, "sign": s, "repetition": r, "token": f"sign{s}", "n_frames": 12}
             for p in ("P1", "P2", "P3", "P4", "P5") for s in range(1, n_signs + 1) for r in range(1, reps + 1)]
    return make_splits(clips, [f"sign{s}" for s in range(1, n_signs + 1)])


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


def test_paksign_plan_is_stage_l_plan_and_guarded(tmp_path):
    import l_train_run as LT
    sp = synthetic_splits()
    for fold in S_FOLDS:
        p, q = paksign_plan(sp, fold), training_plan("L4G1", sp, "S", fold)
        for key in ("train_ids", "test_ids", "out_tokens", "target", "forbidden"):
            assert p[key] == q[key]
        train, test = split_parts(sp, "S", fold)
        assert set(p["test_ids"]) == set(test) and not set(p["train_ids"]) & p["forbidden"]
        assert {sp["clips"][k]["signer"] for k in p["test_ids"]} == {fold}
        bad = copy.deepcopy(sp)
        bad["S"][fold]["train"].append(bad["S"][fold]["test"][0])
        with pytest.raises(ForbiddenClipError):
            paksign_plan(bad, fold)
    pack = tmp_path / "pack.npz"
    write_tiny_pack(pack, sp)
    plan = paksign_plan(sp, "P2")
    for v in ("FG1", "G3", "S100"):
        comp, _ = LT.load_training(str(pack), sp, plan, pipeline_of(v), variation_of(v), 600, run_seed("paksign", v, "S", "P2"))
        f, toks, _, _ = comp.example_counted(0)
        assert toks[0] in plan["out_tokens"] and f.shape[1] == 191
        t = plan["test_ids"][0]
        bad = dict(plan, train_ids=plan["train_ids"] + [t], target=dict(plan["target"], **{t: plan["out_tokens"][0]}))
        with pytest.raises(ForbiddenClipError):
            LT.load_training(str(pack), sp, bad, pipeline_of(v), variation_of(v), 600, 0)


# ------------------------------------------------------------------ the vote and the turned counts
def member(name, rows, tokens=("a", "b", "c")):
    return {"name": name, "tokens": list(tokens), "rows": rows}


def rows_of(scores, ref="a", tokens=("a", "b", "c")):
    return [{"id": f"c{i}", "ref": ref, "top1": tokens[int(np.argmax(s))], "scores": list(s)}
            for i, s in enumerate(scores)]


def test_turned_counts():
    assert turned([True, True, False, False], [False, True, True, False]) == \
        {"turned_right": 1, "turned_wrong": 1, "net": 0}
    with pytest.raises(ValueError):
        turned([True], [True, False])


def test_vote_hand_made():
    import v_score_runs as VS
    base = member("base", rows_of([[0, -2, -9], [0, -2, -9], [-2, 0, -9], [-2, 0, -9]]))   # right, right, wrong, wrong
    g = [member(f"G{j}", rows_of([[-1, 0, -9], [-3, 0, -9], [0, -1, -9], [-1, 0, -9]])) for j in (1, 2, 3)]
    # sums: c0 [-3,-2] b; c1 [-9,-2] b; c2 [-2,-3] a; c3 [-5,0] b
    v = VS.do_vote([base] + g, base)
    assert (v["correct"], v["n"], v["turned_right"], v["turned_wrong"]) == (1, 4, 1, 2)
    assert v["top1"] == pytest.approx(25.0)
    assert VS.consistent([base] + g) is None
    assert "sign lists" in VS.consistent([base, member("x", base["rows"], tokens=("b", "a", "c"))])
    assert "test clips" in VS.consistent([base, member("x", base["rows"][:3])])
    other = copy.deepcopy(base)
    other["rows"][0]["ref"] = "b"
    assert "references" in VS.consistent([base, member("x", other["rows"])])


# ------------------------------------------------------------------ the scorer
def write_run(d: Path, settings: dict, rows: list[dict]):
    d.mkdir(parents=True)
    (d / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    (d / "decoded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "done.json").write_text("{}", encoding="utf-8")


def test_scorer_withholds_missing_and_refuses_mismatch(tmp_path):
    import v_score_runs as VS
    tokens = ["a", "b", "c"]
    runs, wr, kb, lr = tmp_path / "v", tmp_path / "w", tmp_path / "k1", tmp_path / "l"
    kb.mkdir()
    right, wrong = [0.0, -1.0, -9.0], [-1.0, 0.0, -9.0]
    base_rows = rows_of([right, right, wrong, wrong])               # 50 %
    for p in S_FOLDS:
        (kb / f"{p}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in base_rows), encoding="utf-8")
        (kb / f"{p}.meta.json").write_text(json.dumps({"tokens": tokens, "arm": "K1", "protocol": "S", "fold": p}),
                                           encoding="utf-8")
        write_run(lr / f"L3_K1_S_{p}_3000", {"stage": "L", "variant": "L3", "arm": "K1", "protocol": "S", "fold": p,
                                             "tokens": tokens}, rows_of([right, right, right, wrong]))   # 75 %
        for v in ("G1", "G2", "G3", "S100", "S200", "S300", "FG1", "FG2", "FG3"):
            if (v, p) == ("G2", "P3"):
                continue                                           # a missing run
            rows = rows_of([right, right, right, right])
            if (v, p) == ("FG3", "P5"):
                rows = rows + [{"id": "c9", "ref": "a", "top1": "a", "scores": right}]   # other test clips
            write_run(runs / run_name("paksign", v, "S", p, 3000), {"stage": "V", "variant": v, "tokens": tokens}, rows)
    res = VS.score(VS.Sources(runs, wr, kb, lr, 3000))
    pk = res["settings"]["paksign"]
    assert "V2_G2_K1_S_P3_3000" in res["missing_runs"] and "W1_c1_n26_o0_3000" in res["missing_runs"]
    assert pk["per_unit"]["P3"]["votes"]["groups"] is None and pk["votes"]["groups"] is None
    assert pk["readings"]["groups_vote_minus_base"]["reading"] is None
    assert pk["readings"]["groups_vote_minus_seeds_vote"]["reading"] is None        # needs the groups vote
    assert pk["single_means"]["G2"] is None and pk["single_means"]["G1"] == pytest.approx(100.0)
    s = pk["votes"]["seeds"]                                       # base + three all-right models: every clip right
    assert s["mean"] == pytest.approx(100.0) and (s["turned_right"], s["turned_wrong"]) == (10, 0)
    assert pk["readings"]["seeds_vote_minus_base"] == {"diff": pytest.approx(50.0), "reading": "helps"}
    assert pk["readings"]["filling_F_minus_base"] == {"diff": pytest.approx(25.0), "reading": "helps"}
    assert pk["per_unit"]["P5"]["votes"]["filled_groups"] is None and pk["votes"]["filled_groups"] is None
    assert any("P5 filled_groups" in p and "test clips" in p for p in res["problems"])
    assert pk["per_unit"]["P4"]["votes"]["filled_groups"]["correct"] == 4
    assert res["settings"]["w34_n26"]["readings"]["filling_F_minus_base"]["reading"] is None
    assert all(r["reading"] is None for r in res["settings"]["w34_n8"]["readings"].values())
    assert res["n_runs_found_done"] == 44
    md = VS.markdown(res)
    assert "withheld" in md and "V2_G2_K1_S_P3_3000" in md
