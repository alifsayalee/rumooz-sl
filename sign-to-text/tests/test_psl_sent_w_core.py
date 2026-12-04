"""Stage W (PSL_SENTENCE_PLAN.md, Addendum 31): the signer orders (fixed, nested), test signers never training signers,
a curve run can draw only clips of its n signers (guard and draws), the per-word signer count, the W.2 other-source
lists (no PakSign clip, no W34 test signer's clip) and the share of other-source examples, the run list, and the
scorer's bins on a hand-made case. Reads the extra pack (42 MB) and the small JSON files; the stage-B pack
(psl_sent_b_points_v1.npz) is never loaded."""
from __future__ import annotations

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
from rumooz_ml.psl_sent.k_data import KComposer  # noqa: E402
from rumooz_ml.psl_sent.w_data import (BINS, CURVE_RUNS, W_CURVE, W_PLUS, WPlusComposer, all_runs, bin_of,  # noqa: E402
                                       check_plus_lists, check_spec, check_w34_inputs, curve_doc_from, curve_key,
                                       curve_plan, plus_clip_lists, run_name, same_doc, signer_counts, signer_order)

EXTRA = ROOT / "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"
SIGNERS = ROOT / "configs/psl_sent/d_signers.json"
WORDS = ROOT / "configs/psl_sent/d_words.csv"
K_SPLITS = ROOT / "configs/psl_sent/k_splits.json"
need_extra = pytest.mark.skipif(not EXTRA.exists(), reason="extra pack not here")


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def w34():
    signers, rows, problems = check_w34_inputs(EXTRA, SIGNERS, WORDS)
    assert problems == []
    return signers, rows


# ------------------------------------------------------------------ the signer orders
def test_signer_orders_fixed_and_nested():
    doc, sg = load(ROOT / W_CURVE), load(SIGNERS)
    tr = sg["training"]
    assert len(tr) == 26 and doc["training_signers"] == sorted(tr)
    for o in ("0", "1", "2"):
        again = signer_order(tr, int(o))
        assert again == doc["orders"][o] == signer_order(list(reversed(tr)), int(o))   # fixed, input order irrelevant
        assert sorted(again) == sorted(tr)
        assert again == [sorted(tr)[int(i)] for i in np.random.default_rng([20261205, int(o)]).permutation(26)]
    assert doc["orders"]["0"] != doc["orders"]["1"] != doc["orders"]["2"]
    runs = doc["runs"]
    assert sorted((r["n"], r["order_seed"]) for r in runs.values()) == sorted(CURVE_RUNS) and len(runs) == 14
    for r in runs.values():
        assert r["signers"] == doc["orders"][str(r["order_seed"])][:r["n"]]
    for (n1, o1) in CURVE_RUNS:
        for (n2, o2) in CURVE_RUNS:
            if o1 == o2 and n1 < n2:
                assert set(runs[curve_key(n1, o1)]["signers"]) < set(runs[curve_key(n2, o2)]["signers"])
    assert runs["n02_o0"]["signers"][:1] == runs["n01_o0"]["signers"]


def test_no_test_signer_is_a_training_signer():
    doc, sg = load(ROOT / W_CURVE), load(SIGNERS)
    test = set(sg["test"])
    assert len(test) == 8 and not test & set(sg["training"]) and doc["test_signers"] == sg["test"]
    for r in doc["runs"].values():
        assert not set(r["signers"]) & test and set(r["signers"]) <= set(sg["training"])
    assert not set(doc["orders"]["0"]) & test


@need_extra
def test_curve_doc_rebuilds_from_the_inputs(w34):
    signers, rows = w34
    doc = load(ROOT / W_CURVE)
    assert same_doc(doc, curve_doc_from(EXTRA, SIGNERS, signers, rows))
    assert len(doc["words"]) == 81 and doc["test"]["clips"] == 853 and doc["test"]["words"] == 79
    assert doc["runs"]["n26_o0"]["clips"] == 3234


# ------------------------------------------------------------------ a curve run draws only its n signers' clips
@need_extra
@pytest.mark.parametrize("n,o", [(1, 0), (2, 1)])
def test_curve_run_guard_and_draws(w34, n, o):
    from rumooz_ml.psl_sent.pack import PointsPack, prepare
    signers, rows = w34
    doc = load(ROOT / W_CURVE)
    plan = curve_plan(doc, rows, n, o)
    mine, test = set(plan["signers"]), set(signers["test"])
    assert {person_of_key(k) for k in plan["train_ids"]} == mine
    assert len(plan["test_ids"]) == 853 and {person_of_key(k) for k in plan["test_ids"]} == test
    every = {r["key"] for r in rows}
    assert plan["forbidden"] == every - set(plan["train_ids"])
    assert set(plan["test_ids"]) <= plan["forbidden"]
    assert {r["key"] for r in rows if r["source"] == "wlpsl"} <= plan["forbidden"]
    other = [r["key"] for r in rows if r["source"] == "w34" and r["person"] not in mine and r["person"] not in test]
    assert other and set(other) <= plan["forbidden"]
    pack = PointsPack(EXTRA, guard=BGuard(plan["forbidden"]))
    for k in (plan["test_ids"][0], other[0], next(r["key"] for r in rows if r["source"] == "wlpsl")):
        with pytest.raises(ForbiddenClipError):
            pack.raw(k)
    by_tok = {}
    for k in plan["train_ids"]:
        by_tok.setdefault(plan["target"][k], []).append(prepare(pack.raw(k)))
    comp = KComposer(by_tok, plan["out_tokens"], 600, o, forbidden_keys=plan["forbidden"])
    assert {person_of_key(c.key) for cl in comp.clips.values() for c in cl} == mine
    assert comp.single_tokens == sorted(w for w, c in plan["signer_count"].items() if c > 0)
    seen = set()                                    # the draws of KComposer.example_counted, replayed
    for i in range(300):
        rng = np.random.default_rng([comp.seed, 0, i])
        t = comp.single_tokens[int(rng.integers(len(comp.single_tokens)))]
        c = comp.clips[t][int(rng.integers(len(comp.clips[t])))]
        assert c.gloss == t or plan["target"][c.key] == t
        seen.add(person_of_key(c.key))
    assert seen <= mine
    _, toks, _, _ = comp.example_counted(0)
    assert toks[0] in comp.single_tokens
    test_clip = prepare(PointsPack(EXTRA).raw(plan["test_ids"][0]))     # a test clip handed over is refused
    with pytest.raises(ForbiddenClipError):
        KComposer({plan["test_target"][plan["test_ids"][0]]: [test_clip]}, plan["out_tokens"], 600, 0,
                  forbidden_keys=plan["forbidden"])


@need_extra
def test_curve_plan_refuses_a_test_signer_in_the_document(w34):
    signers, rows = w34
    doc = json.loads(json.dumps(load(ROOT / W_CURVE)))
    doc["runs"]["n01_o0"]["signers"] = [signers["test"][0]]
    with pytest.raises(ForbiddenClipError):
        curve_plan(doc, rows, 1, 0)


# ------------------------------------------------------------------ the per-word signer count
def test_signer_count_hand_made():
    rows = [{"source": "w34", "person": p, "word": w} for p, w in
            [("A", "x"), ("A", "x"), ("A", "y"), ("B", "x"), ("C", "z"), ("T", "y")]]
    rows.append({"source": "wlpsl", "person": None, "word": "x"})
    assert signer_counts(rows, ["A", "B"], ["x", "y", "z", "q"]) == {"x": 2, "y": 1, "z": 0, "q": 0}
    assert signer_counts(rows, ["C"], ["x", "z"]) == {"x": 0, "z": 1}


@need_extra
def test_signer_count_real(w34):
    signers, rows = w34
    doc = load(ROOT / W_CURVE)
    for key in ("n26_o0", "n04_o1", "n01_o2"):
        r = doc["runs"][key]
        for w in doc["words"]:
            ps = {x["person"] for x in rows if x["source"] == "w34" and x["word"] == w and x["person"] in r["signers"]}
            assert r["signer_count"][w] == len(ps)
    plan = curve_plan(doc, rows, 1, 0)
    assert all(plan["signer_count"][w] in (0, 1) for w in plan["out_tokens"])


# ------------------------------------------------------------------ W.2 other-source lists
def test_plus_lists_hold_no_paksign_and_no_test_signer_clip():
    doc, sg, sp = load(ROOT / W_PLUS), load(SIGNERS), load(K_SPLITS)
    assert list(doc["words"]) == sp["tokens"]
    assert check_plus_lists(doc, sp["clips"].keys(), sg["test"]) == []
    lists = plus_clip_lists(doc)
    for t, lst in lists.items():
        for s, k in lst:
            assert k not in sp["clips"]
            if s == "w34":
                assert person_of_key(k) in set(sg["training"]) and person_of_key(k) not in set(sg["test"])
                assert k.split("/")[1] == t.lower()
            else:
                assert k.split("/")[0] in ("dict", "hfad_m1", "person205", "person255")
        v = doc["words"][t]
        assert v["counts"]["total"] == len(lst) == sum(v["counts"][s] for s in ("dict", "hfad", "w34"))
    s = doc["summary"]
    assert s["words_with_dict_or_hfad"] == 44 and s["words_with_w34"] == 11 and s["words_with_three_hfad_signers"] == 17
    assert s["w34_words"] == ["brother", "cold", "come", "difficult", "father", "happy", "open", "sad", "say", "see", "you"]
    bad = json.loads(json.dumps(doc))
    bad["words"]["you"]["w34"].append(f"w34/you/{sg['test'][0]}_sample_01")
    bad["words"]["you"]["dict"].append(next(iter(sp["clips"])))
    probs = check_plus_lists(bad, sp["clips"].keys(), sg["test"])
    assert any("test signer" in p for p in probs) and any("PakSign clip" in p for p in probs)


def tiny_prepared(key, signer, token, n=40, seed=0):
    from rumooz_ml.psl_sent.pack import RawClip, prepare
    rng = np.random.default_rng(seed)
    xy = np.full((n, 75, 2), np.nan, np.float32)
    xy[:, :33] = rng.uniform(0.3, 0.7, size=(n, 33, 2))
    xy[:, 11] = (0.6, 0.4)
    xy[:, 12] = (0.4, 0.4)
    xy[:, 33:75] = rng.uniform(0.3, 0.7, size=(n, 42, 2))
    raw = RawClip(key, signer, token, "", xy, None, np.arange(n) * 40.0, 25.0, 480, 480, 0, n - 1, False)
    return prepare(raw)


def test_plus_composer_share_and_refusals():
    tokens = ["a", "b", "c"]
    pak = {t: [tiny_prepared(f"P{j}_{t}", f"P{j}", t, seed=j + 3 * i) for j in (1, 2)] for i, t in enumerate(tokens)}
    other = {"a": [("dict", tiny_prepared("dict/a#r1", "psl_dict", "a", seed=20))],
             "b": [("w34", tiny_prepared("w34/b/Person_002_sample_01", "w34_Person_002", "b", seed=21)),
                   ("hfad", tiny_prepared("hfad_m1/b", "hfad_m1", "b", seed=22))]}
    comp = WPlusComposer(pak, tokens, 600, seed=4, forbidden_keys=set(), other_by_token=other,
                         test_persons=["Person_021"])
    n_tok, n_other, srcs = {t: 0 for t in tokens}, {t: 0 for t in tokens}, set()
    for i in range(1200):
        _, toks, kind, _ = comp.example_counted(i)
        n_tok[toks[0]] += 1
        src = kind.split(":")[0]
        srcs.add(src)
        n_other[toks[0]] += src != "paksign"
    for t in ("a", "b"):
        assert abs(n_other[t] / n_tok[t] - 0.5) < 0.07, (t, n_other[t], n_tok[t])
    assert n_other["c"] == 0 and srcs == {"paksign", "dict", "w34", "hfad"}
    assert all(abs(n_tok[t] / 1200 - 1 / 3) < 0.06 for t in tokens)     # the sign is drawn evenly
    with pytest.raises(ForbiddenClipError):                                # a W34 test signer's clip
        WPlusComposer(pak, tokens, 600, 0, other_by_token={"a": [("w34", tiny_prepared(
            "w34/a/Person_021_sample_01", "w34_Person_021", "a"))]}, test_persons=["Person_021"])
    with pytest.raises(ForbiddenClipError):                                # a PakSign clip as "other"
        WPlusComposer(pak, tokens, 600, 0, other_by_token={"a": [("dict", pak["a"][0])]})
    with pytest.raises(ForbiddenClipError):                                # a forbidden key
        WPlusComposer(pak, tokens, 600, 0, forbidden_keys={"dict/a#r1"}, other_by_token=other)
    with pytest.raises(ForbiddenClipError):                                # a PakSign test clip in training
        WPlusComposer(pak, tokens, 600, 0, forbidden_keys={"P1_a"}, other_by_token=other)


# ------------------------------------------------------------------ the runs
def test_run_list_and_names():
    runs = all_runs(3000)
    assert len(runs) == 33 and sum(r[0] == "curve" for r in runs) == 28 and sum(r[0] == "paksign_plus" for r in runs) == 5
    names = [run_name(*r) for r in runs]
    assert len(set(names)) == 33 and "W1_c1_n04_o1_3000" in names and "W2_K1plus_S_P3_3000" in names
    for r in runs:
        check_spec(*r[:4])
    for bad in (("curve", "c1", "16", "1"), ("curve", "K1", "1", "0"), ("paksign_plus", "K1", "R", "0"),
                ("paksign_plus", "c1", "S", "P1"), ("other", "c1", "1", "0")):
        with pytest.raises(ValueError):
            check_spec(*bad)


# ------------------------------------------------------------------ the scorer
def test_bins():
    assert [bin_of(c) for c in (0, 1, 2, 3, 4, 5, 8, 9, 30)] == ["0", "1", "2", "3-4", "3-4", "5-8", "5-8", "9+", "9+"]
    assert [b[0] for b in BINS] == ["0", "1", "2", "3-4", "5-8", "9+"]


def _write_run(base, name, settings, rows):
    d = base / name
    d.mkdir(parents=True)
    (d / "settings.json").write_text(json.dumps(dict(settings, stage="W")), encoding="utf-8")
    with open(d / "decoded.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (d / "done.json").write_text("{}", encoding="utf-8")


def test_scorer_bins_hand_made(tmp_path):
    import w_score_runs as WS
    # counts and right / wrong per clip: bins 0: 2 clips 0 right; 1: 1/1; 2: 1/0; 3-4: 2/1; 5-8: 2/2; 9+: 2/1
    cases = [(0, False), (0, False), (1, True), (2, False), (3, True), (4, False), (5, True), (8, True), (9, False),
             (12, True)]
    rows = [{"id": f"c{i}", "ref": "w", "top1": "w" if ok else "v", "top5": ["w"], "n_train_signers": c}
            for i, (c, ok) in enumerate(cases)]
    for n, o in CURVE_RUNS:
        _write_run(tmp_path, run_name("curve", "scratch", str(n), str(o), 10), {"exp": "curve"}, rows)
    res, csv_rows = WS.score(tmp_path, 10, None)
    sc = res["curve"]["scratch"]
    want = {"0": (2, 0), "1": (1, 1), "2": (1, 0), "3-4": (2, 1), "5-8": (2, 2), "9+": (2, 1)}
    for lab, (n, c) in want.items():
        assert (sc["bins_n26"][lab]["clips"], sc["bins_n26"][lab]["correct"]) == (n, c)
        assert (sc["bins_pooled"][lab]["clips"], sc["bins_pooled"][lab]["correct"]) == (14 * n, 14 * c)
    assert sc["table"]["1"]["mean"] == pytest.approx(50.0) and sc["table"]["26"]["orders"] == {"0": 50.0}
    assert len(csv_rows) == 14 and csv_rows[0][3:] == [5, 10]
    c1 = res["curve"]["c1"]                                  # no c1 run: named, pooled table withheld
    assert c1["bins_pooled"] is None and len(c1["missing"]) == 14 and c1["table"]["1"]["mean"] is None
    assert res["paksign_plus"]["reading"] is None and len(res["paksign_plus"]["missing"]) == 5
    assert any("withheld" in p for p in res["problems"])
    md = WS.markdown(res)
    assert "| 9+ | 2 | 1 | 50.00 |" in md and "| 9+ | 28 | 14 | 50.00 |" in md


def test_scorer_paksign_plus_rule(tmp_path):
    import w_score_runs as WS
    k = {"S": {"K1": {"steps": 10, "top1": {"mean": 78.0},
                      "per_signer": {f: {"top1": 78.0, "n": 100, "top1_correct": 78} for f in ("P1", "P2", "P3", "P4", "P5")}}}}
    kp = tmp_path / "k.json"
    kp.write_text(json.dumps(k), encoding="utf-8")
    runs = tmp_path / "runs"
    for f, right in zip(("P1", "P2", "P3", "P4", "P5"), (81, 82, 80, 81, 81)):
        rows = [{"id": str(i), "ref": "a", "top1": "a" if i < right else "b", "top5": ["a"]} for i in range(100)]
        _write_run(runs, run_name("paksign_plus", "K1", "S", f, 10), {"exp": "paksign_plus", "data": {"test_clips": 100},
                                                                      "other_source_share_of_examples": 0.4}, rows)
    res, _ = WS.score(runs, 10, kp)
    p = res["paksign_plus"]
    assert p["mean"] == pytest.approx(81.0) and p["difference_points"] == pytest.approx(3.0)
    assert p["reading"].startswith("helps")
