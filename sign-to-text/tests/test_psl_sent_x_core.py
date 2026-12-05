"""Stage X (PSL_SENTENCE_PLAN.md, Addendum 37): the run table, the seeds, check_spec, the two halves of the PakSign
words, the training plans and their guards (the held-out HFAD signer, X.2's PakSign guard), X.2's whole start model,
the composer of X.2, the closed answer and the rank of a test clip, and the scorer (withholding on missing runs).
The real pack columns, configs and the D1_ALL_seed0_8N model are read only when they exist (no points of the stage-B
pack are loaded)."""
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
from rumooz_ml.psl_sent.k_data import top_k_signs  # noqa: E402
from rumooz_ml.psl_sent.x_data import (ALL, HFAD3, HFAD_SIGNERS, N_RUNS, X2_FOLDS, XMixComposer, all_runs, block,  # noqa: E402
                                       check_halves, check_spec, clip_answer, closed_best, draw_halves,
                                       halves_doc_from, order_of, rank_of, read_json_file, run_name, run_seed,
                                       same_doc, saves_model, x2_plan, x2_tests)

CFG = ROOT / "configs/psl_sent"
POINTS = ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
EXTRA = ROOT / "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"
D_MODEL = ROOT / "results/kaggle_alifsayali_rumooz-psl-sent-d/psl_sent_d_runs/D1_ALL_seed0_8N/model.pt"
HALVES_FILE = CFG / "x_halves.json"
need_packs = pytest.mark.skipif(not (POINTS.exists() and EXTRA.exists()), reason="the stage-B / extra packs are not here")


# ------------------------------------------------------------------ the run table
def test_the_18_runs():
    runs = all_runs()
    names = [run_name(*r) for r in runs]
    assert len(runs) == N_RUNS == 18 and len(set(names)) == 18
    for r in runs:
        check_spec(*r[:3])
    assert [r[0] for r in runs[:10]] == ["x2"] * 10 and runs[10] == ("x1", "p0", ALL, 27658)
    assert runs[11] == ("x1", "p0", HFAD3, 27658) and "X1_p0_HFAD3_27658" in names
    x1 = [r for r in runs if r[0] == "x1"]
    assert len(x1) == 8 and all(r[3] == 27658 for r in x1)
    assert {(r[1], r[2]) for r in x1} == ({("p0", ALL), ("p0", HFAD3)} |
                                          {(a, s) for a in ("p0", "scratch") for s in HFAD_SIGNERS})
    x2 = [r for r in runs if r[0] == "x2"]
    assert {(r[1], r[2]) for r in x2} == {(f, h) for f in X2_FOLDS for h in ("A", "B")} and all(r[3] == 3000 for r in x2)
    assert [run_name(*r) for r in runs if saves_model(*r[:3])] == ["X1_p0_ALL_27658"]
    assert "X1_scratch_person205_27658" in names and "X2_D1_P3_A_3000" in names


def test_seeds():
    assert all(run_seed("x1", a, s) == 0 for a in ("p0", "scratch") for s in HFAD_SIGNERS + (ALL, HFAD3))
    assert [run_seed("x2", f, "A") for f in X2_FOLDS] == [0, 1, 2, 3, 4] and run_seed("x2", "P4", "B") == 3


@pytest.mark.parametrize("bad", [("x1", "scratch", ALL), ("x1", "scratch", "HFAD3"), ("x1", "p1", "hfad_m1"), ("x1", "p0", "person999"),
                                 ("x2", "P6", "A"), ("x2", "P1", "C"), ("x3", "P1", "A"), ("x2", "p0", "ALL")])
def test_check_spec_refuses(bad):
    import x_run_grid as XG
    with pytest.raises(ValueError):
        check_spec(*bad)
    with pytest.raises(ValueError):
        XG.parse_item(":".join(bad) + ":3000")


def test_rehearsal_runs_cover_every_path():
    import x_pack as XP
    import x_run_grid as XG
    src = (ROOT / "scripts/psl_sent/x_kaggle_driver.py").read_text(encoding="utf-8")
    vals = {t.id: n.value for n in ast.parse(src).body if isinstance(n, ast.Assign) for t in n.targets
            if isinstance(t, ast.Name)}
    assert ast.literal_eval(vals["REHEARSAL"]) is False and ast.literal_eval(vals["RUNS"]) is None
    runs = [XG.parse_item(f"{r}:20") for r in ast.literal_eval(vals["REHEARSAL_RUNS"])]
    assert any(r[0] == "x1" and r[1] == "p0" and r[2] in HFAD_SIGNERS for r in runs)       # held-out signer, p0
    assert any(saves_model(*r[:3]) for r in runs)                                       # the ALL run saves a model
    assert any(r[0] == "x2" for r in runs)
    assert src.count(XP.REHEARSAL_LINE) == 1


# ------------------------------------------------------------------ the halves
def test_draw_halves_hand_made():
    words = [f"w{i:02d}" for i in range(44)]
    a, b = draw_halves(list(reversed(words)))                 # the input order does not matter (sorted first)
    a2, b2 = draw_halves(words)
    assert (a, b) == (a2, b2) and len(a) == len(b) == 22 and not set(a) & set(b) and set(a) | set(b) == set(words)
    perm = np.random.default_rng(20261206).permutation(44)
    assert a == [words[int(i)] for i in perm[:22]]


@pytest.mark.skipif(not HALVES_FILE.exists(), reason="x_halves.json not written")
def test_halves_are_22_and_22_and_equal_the_config():
    doc = read_json_file(HALVES_FILE)
    assert check_halves(doc) == [] and len(doc["A"]) == 22 and len(doc["B"]) == 22
    assert same_doc(doc, halves_doc_from(CFG / "k_splits.json", CFG / "d_vocab.json"))
    tokens = set(json.loads((CFG / "d_vocab.json").read_text(encoding="utf-8"))["tokens"])
    assert set(doc["A"]) | set(doc["B"]) <= tokens


# ------------------------------------------------------------------ X.1: the held-out signer's clips are refused
def stage_d_inputs():
    from rumooz_ml.psl_sent.b_data import forbidden_for_run, pack_columns, read_cslr, read_folds
    from rumooz_ml.psl_sent.c_compose import ALL as C_ALL, sets_with_all
    from rumooz_ml.psl_sent.d_data import extra_forbidden
    from rumooz_ml.psl_sent.w_data import check_w34_inputs
    from rumooz_ml.psl_sent.x_data import own_word_clips
    tokens = json.loads((CFG / "d_vocab.json").read_text(encoding="utf-8"))["tokens"]
    signers, wrows, problems = check_w34_inputs(EXTRA, CFG / "d_signers.json", CFG / "d_words.csv")
    assert not problems
    erows = [{k: v for k, v in r.items() if k not in ("word", "person")} for r in wrows]
    sets, t2, t5 = read_folds(CFG / "b_folds")
    sets = sets_with_all(sets, {n: s.tokens for n, s in read_cslr(ROOT).items()})
    bcols = pack_columns(POINTS)
    d_why = forbidden_for_run(bcols, "B1", C_ALL, sets, t2, t5)
    ewhy = extra_forbidden(erows, signers)
    return tokens, signers, erows, bcols, t5, d_why, ewhy, own_word_clips(bcols, erows, d_why, ewhy, tokens)


@need_packs
def test_heldout_signer_clips_all_forbidden_and_refused():
    from rumooz_ml.psl_sent.x_data import x1_plan, x1_tests
    tokens, signers, erows, bcols, t5, d_why, ewhy, own = stage_d_inputs()
    # D1_ALL's single-sign clips = what stage D recorded for D1_ALL_seed0_8N (14,343 dict / hfad + 3,234 W34)
    assert len(own) == 14343 + 3234 and len(d_why) == 921 and len(ewhy) == 1101
    sp = read_json_file(CFG / "k_splits.json")
    allp = x1_plan(own, bcols, d_why, ewhy, ALL)
    assert len(allp["train"]) == len(own)
    for held in HFAD_SIGNERS:
        p = x1_plan(own, bcols, d_why, ewhy, held)
        mine = [str(k) for k, sg in zip(bcols["key"], bcols["signer"]) if str(sg) == held]
        srcs = {str(s) for s, sg in zip(bcols["source"], bcols["signer"]) if str(sg) == held}
        assert srcs == {"hfad", "hfad_sentence"} and len(mine) == 767 + 13
        assert set(mine) <= set(p["forbidden_points"])                     # words AND sentences
        assert not any(r["person"] == held for r in p["train"]) and len(p["train"]) == len(own) - 767
        g = BGuard(p["forbidden_points"], p["forbidden_points"])
        word = next(k for k, s, sg in zip(bcols["key"], bcols["source"], bcols["signer"])
                    if str(sg) == held and str(s) == "hfad")
        sent = next(k for k, s, sg in zip(bcols["key"], bcols["source"], bcols["signer"])
                    if str(sg) == held and str(s) == "hfad_sentence")
        for k in (str(word), str(sent), t5["items"][0]["clip_id"]):
            with pytest.raises(ForbiddenClipError):
                g.check(key=k)
        other = next(r["key"] for r in p["train"] if r["source"] == "hfad")
        g.check(key=other)                                                  # a training clip passes
        t = x1_tests(bcols, erows, signers, t5, sp, tokens, held)
        assert len(t["heldout"]) == 767 and len({i["ref"] for i in t["heldout"]}) == 721
        assert (len(t["w34_test"]), len(t["paksign"]), len(t["wlpsl"]), len(t["test5"])) == (853, 1081, 208, 300)
        assert {i["id"] for i in t["w34_test"]} <= set(p["forbidden_extra"])
        assert p["people"] and min(p["people"].get(i["ref"], 0) for i in t["heldout"]) >= 1
    # HFAD3 (Addendum 38): all three HFAD signers out; their words keep at most the dictionary signer (+ W34 people)
    p = x1_plan(own, bcols, d_why, ewhy, HFAD3)
    hfad = [str(k) for k, s in zip(bcols["key"], bcols["source"]) if str(s) in ("hfad", "hfad_sentence")]
    assert len(hfad) == 3 * (767 + 13) and set(hfad) <= set(p["forbidden_points"])
    assert len(p["train"]) == len(own) - 3 * 767 and not any(r["source"] == "hfad" for r in p["train"])
    assert not any(r["person"] in HFAD_SIGNERS for r in p["train"])
    t = x1_tests(bcols, erows, signers, t5, sp, tokens, HFAD3)
    assert len(t["heldout"]) == 3 * 767 and len({i["ref"] for i in t["heldout"]}) == 721
    assert {i["signer"] for i in t["heldout"]} == set(HFAD_SIGNERS)
    assert not {i["id"] for i in t["heldout"]} & {r["key"] for r in p["train"]}
    g = BGuard(p["forbidden_points"], p["forbidden_points"])
    with pytest.raises(ForbiddenClipError):
        g.check(key=t["heldout"][0]["id"])


# ------------------------------------------------------------------ X.2: the PakSign guard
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


@pytest.mark.skipif(not HALVES_FILE.exists(), reason="x_halves.json not written")
def test_x2_paksign_guard_refuses_heldout_and_other_half(tmp_path):
    from rumooz_ml.psl_sent.pack import PointsPack
    sp = read_json_file(CFG / "k_splits.json")
    doc = read_json_file(HALVES_FILE)
    own = [{"key": "dict/x#r1", "pack": "points", "source": "dict", "token": "able", "person": "psl_dict"}]
    pack = tmp_path / "pak.npz"
    write_tiny_pack(pack, sp)
    for fold in ("P1", "P4"):
        for half in ("A", "B"):
            p = x2_plan(own, sp, doc, fold, half)
            other = set(doc["B" if half == "A" else "A"])
            assert all(sp["clips"][k]["signer"] != fold and sp["clips"][k]["token"] in set(doc[half])
                       for k in p["pak_train"])
            held = next(k for k, c in sp["clips"].items() if c["signer"] == fold and c["token"] in set(doc[half]))
            oth = next(k for k, c in sp["clips"].items() if c["signer"] != fold and c["token"] in other)
            g = PointsPack(pack, guard=BGuard(p["forbidden_paksign"], p["forbidden_paksign"]))
            for k in (held, oth):
                with pytest.raises(ForbiddenClipError):
                    g.raw(k)
            g.raw(p["pak_train"][0])                                        # a training clip is read
            assert len(p["pak_train"]) + len(p["forbidden_paksign"]) == len(sp["clips"])
            t = x2_tests(sp, [], {"test": []}, doc, fold, half)
            assert {sp["clips"][i["id"]]["signer"] for i in t["T1"] + t["T2"]} == {fold}
            assert {i["ref"] for i in t["T1"]} <= set(doc[half]) and {i["ref"] for i in t["T2"] + t["T3"]} <= other
            assert not {i["id"] for i in t["T1"] + t["T2"] + t["T3"]} & set(p["pak_train"])


# ------------------------------------------------------------------ X.2: D1 loaded whole
@pytest.mark.skipif(not D_MODEL.exists(), reason="D1_ALL_seed0_8N's model is not here")
def test_x2_loads_d1_whole():
    import torch
    import x_train_run as XT
    from rumooz_ml.psl_sent.b_data import RefusedError
    tokens = json.loads((CFG / "d_vocab.json").read_text(encoding="utf-8"))["tokens"]
    model, info = XT.load_whole(D_MODEL, tokens)
    sd = torch.load(D_MODEL, map_location="cpu", weights_only=True)["state_dict"]
    assert torch.equal(model.ctc_head.weight, sd["ctc_head.weight"]) and torch.equal(model.ctc_head.bias, sd["ctc_head.bias"])
    assert model.ctc_head.out_features == 6421
    own = model.state_dict()
    assert set(own) == set(sd) and all(torch.equal(own[k], sd[k]) for k in sd)
    with pytest.raises(RefusedError):
        XT.load_whole(D_MODEL, tokens[::-1])


# ------------------------------------------------------------------ the composer of X.2
def tiny_prepared(key, signer, token, n=30, seed=0):
    from rumooz_ml.psl_sent.pack import RawClip, prepare
    rng = np.random.default_rng(seed)
    xy = np.full((n, 75, 2), np.nan, np.float32)
    xy[:, :33] = rng.uniform(0.3, 0.7, size=(n, 33, 2))
    xy[:, 11] = (0.6, 0.4)
    xy[:, 12] = (0.4, 0.4)
    xy[:, 33:75] = rng.uniform(0.3, 0.7, size=(n, 42, 2))
    return prepare(RawClip(key, signer, token, "", xy, None, np.arange(n) * 40.0, 25.0, 480, 480, 0, n - 1, False))


def test_xmix_composer():
    tokens = ["a", "b", "c", "d"]
    own = {t: [tiny_prepared(f"dict/{t}", "psl_dict", t, seed=i)] for i, t in enumerate(("a", "b", "c"))}
    pak = {"d": [tiny_prepared("P2_S4_V1", "P2", "d", seed=9)]}
    comp = XMixComposer(own, pak, tokens, 600, 0)
    kinds = [comp.example_counted(i)[2].split(":")[0] for i in range(60)]
    assert 15 < kinds.count("paksign") < 45 and set(kinds) == {"paksign", "own"}
    for i in range(30):
        _, toks, kind, _ = comp.example_counted(i)
        assert (toks == ["d"]) == kind.startswith("paksign")
        assert np.array_equal(comp.example_counted(i)[0], comp.example_counted(i)[0])
    with pytest.raises(ForbiddenClipError):
        XMixComposer(own, pak, tokens, 600, 0, forbidden_keys={"P2_S4_V1"})
    with pytest.raises(ForbiddenClipError):
        XMixComposer(own, {"a": own["a"]}, tokens, 600, 0)


# ------------------------------------------------------------------ rank and closed answer of one clip
def test_rank_and_closed_answer_hand_made():
    tokens = ["a", "b", "c", "d", "e"]
    s = np.array([0.1, 0.5, 0.5, -1.0, 0.3])
    assert list(order_of(s)) == [1, 2, 4, 0, 3] == top_k_signs(s, 5)          # a tie goes to the lower index
    assert [rank_of(s, i) for i in range(5)] == [4, 1, 2, 5, 3]
    assert closed_best(s, [0, 2, 4]) == 2 and closed_best(s, [0, 3]) == 0 and closed_best(s, [2, 1]) == 1
    r = clip_answer(s, tokens, 2, [0, 2, 4], {"half_top1": [0, 3]})
    assert r["top10"] == ["b", "c", "e", "a", "d"] and r["top10_scores"] == [0.5, 0.5, 0.3, 0.1, -1.0]
    assert r["rank"] == 2 and r["closed_top1"] == "c" and r["half_top1"] == "a"
    rows = [dict(r, ref="c"), {"rank": 1, "closed_top1": "b", "ref": "b"}, {"rank": 7, "closed_top1": "x", "ref": "y"}]
    b = block(rows)
    assert (b["n"], b["top1"], b["top5"], b["closed"]) == (3, 1, 2, 2) and b["top1_pct"] == pytest.approx(100 / 3)


# ------------------------------------------------------------------ the scorer
def write_run(d: Path, settings: dict, files: dict):
    d.mkdir(parents=True)
    (d / "settings.json").write_text(json.dumps(dict(settings, stage="X")), encoding="utf-8")
    for name, rows in files.items():
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "done.json").write_text("{}", encoding="utf-8")


def rows_of(test, ranks, people=None):
    return [{"test": test, "id": f"{test}{i}", "ref": "w", "rank": k, "closed_top1": "w" if k <= 2 else "v",
             "half_top1": "w", "n_train_people": (people or [2] * len(ranks))[i]} for i, k in enumerate(ranks)]


def test_scorer_withholds_missing_runs(tmp_path):
    import x_score_runs as XS
    runs = tmp_path / "runs"
    for held in HFAD_SIGNERS:
        write_run(runs / run_name("x1", "p0", held, 27658), {"part": "x1"},
                  {"decoded.jsonl": rows_of("heldout", [1, 1, 1, 9], [2, 3, 3, 4]) + rows_of("test5", [1])})
        if held != "person255":                                                # a missing scratch run
            write_run(runs / run_name("x1", "scratch", held, 27658), {"part": "x1"},
                      {"decoded.jsonl": rows_of("heldout", [1, 9, 9, 9])})
    for f in X2_FOLDS:
        for h in ("A", "B"):
            if (f, h) == ("P5", "B"):
                continue                                                       # a missing X.2 run
            write_run(runs / run_name("x2", f, h, 3000), {"part": "x2"},
                      {"decoded_before.jsonl": rows_of("T1", [9, 9]) + rows_of("T2", [9, 9]) + rows_of("T3", [9, 9])
                       + rows_of("w34_test", [1, 1]),
                       "decoded_after.jsonl": rows_of("T1", [1, 1]) + rows_of("T2", [1, 9]) + rows_of("T3", [9, 9])
                       + rows_of("w34_test", [1, 9])})
    res = XS.score(runs)
    assert set(res["missing_runs"]) == {"X1_p0_ALL_27658", "X1_p0_HFAD3_27658", "X1_scratch_person255_27658",
                                        "X2_D1_P5_B_3000"}
    assert res["n_runs_found_done"] == 3 + 2 + 9
    x1 = res["x1"]
    assert x1["means"]["p0"]["heldout"]["top1_pct"] == pytest.approx(75.0)
    assert x1["means"]["scratch"]["heldout"]["top1_pct"] is None
    assert x1["readings"]["p0_minus_scratch_heldout"]["reading"] is None
    hb = x1["runs"]["X1_p0_hfad_m1_27658"]["by_training_people"]["heldout"]
    assert (hb["2"]["n"], hb["3+"]["n"], hb["3+"]["top1"]) == (1, 3, 2)
    x2 = res["x2"]
    assert x2["means"]["after"]["T1"]["top1_pct"] is None and x2["readings"]["T2"]["reading"] is None
    assert x2["share_of_t1_gain"]["T2"] is None
    r = x2["runs"]["X2_D1_P1_A_3000"]["after_minus_before"]
    assert r["T1"]["top1_pct"] == pytest.approx(100.0) and r["T2"]["top1_pct"] == pytest.approx(50.0)
    assert "withheld" in XS.markdown(res)
    # with every run there the readings are made
    write_run(runs / run_name("x2", "P5", "B", 3000), {"part": "x2"},
              {"decoded_before.jsonl": rows_of("T1", [9, 9]) + rows_of("T2", [9, 9]) + rows_of("T3", [9, 9])
               + rows_of("w34_test", [1, 1]),
               "decoded_after.jsonl": rows_of("T1", [1, 1]) + rows_of("T2", [1, 9]) + rows_of("T3", [9, 9])
               + rows_of("w34_test", [1, 9])})
    write_run(runs / run_name("x1", "scratch", "person255", 27658), {"part": "x1"},
              {"decoded.jsonl": rows_of("heldout", [1, 9, 9, 9])})
    res = XS.score(runs)
    x2 = res["x2"]
    assert x2["readings"]["T2"] == {"diff_top1": pytest.approx(50.0), "reading": "carries over to a new person"}
    assert x2["readings"]["T3"]["reading"] == "no carry-over shown"
    assert x2["readings"]["w34_test"]["reading"] == "W34 falls by 3 points or more"
    assert x2["share_of_t1_gain"]["T2"] == pytest.approx(0.5)
    rd = res["x1"]["readings"]["p0_minus_scratch_heldout"]
    assert rd["diff_top1"] == pytest.approx(50.0) and rd["reading"] == "the ASL + ISL start helps a new person here"
