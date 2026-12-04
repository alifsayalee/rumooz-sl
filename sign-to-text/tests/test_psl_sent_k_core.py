"""Stage K (PSL_SENTENCE_PLAN.md, Addendum 20.2, the PakSign baseline): the splits, the one-sign CTC answer, the pilot
rule, the training examples and loading the stage-D encoder with a new 52-sign output layer. Tiny and synthetic; the
real splits file (small JSON) is checked when it exists. No pack is loaded."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))

from rumooz_ml.psl_sent.b_data import ForbiddenClipError  # noqa: E402
from rumooz_ml.psl_sent.k_data import (SPLITS, KComposer, check_splits, choose_length, make_splits,  # noqa: E402
                                       one_sign_scores, read_splits, split_parts, top_k_signs)


def synthetic_clips(n_signs=6, signers=("P1", "P2", "P3", "P4", "P5"), reps=5, drop=((1, "P4", 5), (2, "P2", 4))):
    clips = []
    for p in signers:
        for s in range(1, n_signs + 1):
            for r in range(1, reps + 1):
                if (s, p, r) in drop:
                    continue
                clips.append({"id": f"{p}_S{s}_V{r}", "signer": p, "sign": s, "repetition": r,
                              "token": f"sign{s}", "n_frames": 50})
    return clips, [f"sign{s}" for s in range(1, n_signs + 1)]


def assert_split_rules(sp):
    clips = sp["clips"]
    signs = {c["sign"] for c in clips.values()}
    assert check_splits(sp) == []
    for s in range(5):
        tr, te = split_parts(sp, "R", str(s))
        assert not set(tr) & set(te)                                       # disjoint
        assert set(tr) | set(te) == set(clips)                             # every clip once
        assert {clips[i]["sign"] for i in tr} == signs == {clips[i]["sign"] for i in te}
        for sg in signs:                                                   # stratified: floor(0.2 n) or one more
            n = sum(1 for c in clips.values() if c["sign"] == sg)
            k = sum(1 for i in te if clips[i]["sign"] == sg)
            assert n // 5 <= k <= n // 5 + 1
    r0_train, r0_test = split_parts(sp, "R", "0")
    vtr, vte = split_parts(sp, "V", "0")
    assert set(vtr) | set(vte) == set(r0_train)                            # V inside R0's training part
    assert not (set(vtr) | set(vte)) & set(r0_test) and not set(vtr) & set(vte)
    assert {clips[i]["sign"] for i in vte} == signs == {clips[i]["sign"] for i in vtr}
    for p in sp["S"]:
        tr, te = split_parts(sp, "S", p)
        assert {clips[i]["signer"] for i in te} == {p}                     # whole signers
        assert p not in {clips[i]["signer"] for i in tr}
        assert set(tr) | set(te) == set(clips) and not set(tr) & set(te)


def test_splits_synthetic_rules_and_determinism():
    clips, tokens = synthetic_clips()
    sp = make_splits(clips, tokens)
    assert_split_rules(sp)
    assert len(split_parts(sp, "R", "0")[1]) == int(np.ceil(len(clips) / 5))
    assert make_splits(clips, tokens) == sp                                # fixed: the same every time
    assert split_parts(sp, "R", "0") != split_parts(sp, "R", "1")          # the seeds differ
    bad = make_splits(clips, tokens)
    bad["R"]["2"]["train"].append(bad["R"]["2"]["test"][0])                # a clip in both parts
    assert any("both parts" in b for b in check_splits(bad))
    bad = make_splits(clips, tokens)
    moved = bad["S"]["P1"]["test"].pop()                                   # a P1 clip in P1's training part
    bad["S"]["P1"]["train"].append(moved)
    assert any("S" in b and "P1" in b for b in check_splits(bad))


@pytest.mark.skipif(not (ROOT / SPLITS).exists(), reason="the real splits file is not built")
def test_real_splits_file():
    sp = read_splits(ROOT / SPLITS)
    assert sp["n_clips"] == len(sp["clips"]) == 1279 and len(sp["tokens"]) == 52
    assert_split_rules(sp)
    assert len(split_parts(sp, "R", "0")[1]) == 256 and len(split_parts(sp, "V", "0")[1]) == 256
    assert sorted(sp["S"]) == ["P1", "P2", "P3", "P4", "P5"]


# ------------------------------------------------------------------ the one-sign CTC answer
def brute_force(logp, k, blank=0):
    """log sum over all alignments of length T that collapse to [k]."""
    t_len, width = logp.shape
    tot = -np.inf
    for path in itertools.product(range(width), repeat=t_len):
        out, prev = [], None
        for i in path:
            if i != prev and i != blank:
                out.append(i)
            prev = i
        if out == [k]:
            tot = np.logaddexp(tot, sum(logp[t, i] for t, i in enumerate(path)))
    return tot


def test_one_sign_scores_match_brute_force_and_torch():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 4))
    logp = x - np.log(np.exp(x).sum(-1, keepdims=True))
    sc = one_sign_scores(logp)
    assert sc.shape == (3,)
    for k in (1, 2, 3):
        assert sc[k - 1] == pytest.approx(brute_force(logp, k), abs=1e-9)
    import torch
    lp = torch.tensor(logp, dtype=torch.float64)[:, None, :]
    for k in (1, 2, 3):
        nll = torch.nn.functional.ctc_loss(lp, torch.tensor([[k]]), torch.tensor([5]), torch.tensor([1]),
                                           blank=0, reduction="sum")
        assert -float(nll) == pytest.approx(sc[k - 1], abs=1e-9)


def test_top1_picks_the_sign_with_the_highest_one_sign_score():
    # 4 steps, blank + 3 signs; sign 2 is strong in two steps, sign 3 in one step only
    p = np.full((4, 4), 0.05)
    p[0] = [0.85, 0.05, 0.05, 0.05]
    p[1] = [0.05, 0.05, 0.85, 0.05]
    p[2] = [0.05, 0.05, 0.85, 0.05]
    p[3] = [0.10, 0.05, 0.05, 0.80]
    sc = one_sign_scores(np.log(p))
    top = top_k_signs(sc, 5)
    assert top[0] == 1                       # sign 2 (index 1 of the sign list)
    assert len(top) == 3 and sorted(top) == [0, 1, 2]
    assert top_k_signs(np.array([0.0, 0.0, -1.0]), 2) == [0, 1]       # a tie goes to the lower index
    assert np.all(one_sign_scores(np.zeros((0, 4))) == -np.inf)


def test_choose_length_tie_goes_to_shorter():
    assert choose_length({1500: 80.0, 3000: 85.5, 6000: 85.5}) == 3000
    assert choose_length({1500: 90.0, 3000: 85.5, 6000: 85.5}) == 1500
    assert choose_length({1500: 1.0, 3000: 2.0, 6000: 3.0}) == 6000
    import k_score_runs as KS
    assert KS.choose_length({1500: 70.0, 3000: 70.0, 6000: 60.0}) == 1500
    assert KS.reading(91.5, 0.2) == "above" and KS.reading(90.0, 0.5) == "at Ma'am's level"
    assert KS.reading(89.76, 0.1) == "not reached" and KS.reading(91.9, 0.8) == "at Ma'am's level"


def fake_run(root, arm, proto, fold, steps, n, correct, exact=0):
    import json
    import k_run_grid as G
    d = root / G.run_name(arm, proto, fold, steps)
    d.mkdir()
    (d / "settings.json").write_text(json.dumps({"stage": "K", "arm": arm, "protocol": proto, "fold": fold,
                                                 "steps": steps, "data": {"test_clips": n}}), encoding="utf-8")
    rows = [{"id": f"c{i}", "ref": "a", "top1": "a" if i < correct else "b", "top5": ["a", "b", "c", "d", "e"],
             "hyp": ["a"] if i < exact else []} for i in range(n)]
    (d / "decoded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "done.json").write_text("{}", encoding="utf-8")


def test_scorer_pilot_choice_tables_and_rule(tmp_path):
    import k_score_runs as KS
    for arm, accs in (("K0", (50, 60, 60)), ("K1", (70, 65, 60))):          # K0: tie 3000 / 6000 -> 3000
        for st, c in zip((1500, 3000, 6000), accs):
            fake_run(tmp_path, arm, "V", "0", st, 100, c)
    for s, c in zip("01234", (90, 91, 92, 93, 94)):
        fake_run(tmp_path, "K0", "R", s, 3000, 100, c, exact=80)
        fake_run(tmp_path, "K1", "R", s, 1500, 100, c + 1)
    for p in ("P1", "P2", "P3", "P4", "P5"):
        fake_run(tmp_path, "K0", "S", p, 3000, 50, 25)
        fake_run(tmp_path, "K1", "S", p, 1500, 50, 30)
    fake_run(tmp_path, "K0", "R", "0", 6000, 100, 10)                      # not the chosen length: ignored
    res = KS.score(tmp_path)
    assert res["chosen_steps"] == {"K0": 3000, "K1": 1500} and res["problems"] == []
    r0 = res["R"]["K0"]
    assert [r0["per_seed"][s]["top1"] for s in "01234"] == [90.0, 91.0, 92.0, 93.0, 94.0]
    assert r0["top1"]["mean"] == pytest.approx(92.0) and r0["top1"]["sd"] == pytest.approx(np.std([90, 91, 92, 93, 94], ddof=1))
    assert r0["exact"]["mean"] == pytest.approx(80.0) and r0["top5"]["mean"] == pytest.approx(100.0)
    assert res["S"]["K1"]["top1"]["mean"] == pytest.approx(60.0)
    assert res["rule"]["K0"]["reading"] == "at Ma'am's level"               # 92 - 1.58 = 90.42, not above 91.21
    assert res["rule"]["K1_vs_K0"]["gap_points"] == pytest.approx(1.0)
    assert res["rule"]["K1_vs_K0"]["reading"] == "not read as a difference"
    assert "| K0 | 3000 | 90.00 | 91.00 |" in KS.markdown(res)


# ------------------------------------------------------------------ training examples (D1 kind single)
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


def test_kcomposer_examples_and_guard():
    tokens = ["a", "b", "c"]
    clips = {t: [tiny_prepared(f"P{j}_{t}", f"P{j}", t, seed=j) for j in (1, 2)] for t in tokens}
    comp = KComposer(clips, tokens, 600, seed=0)
    kinds = set()
    for i in range(40):
        f, toks, kind, _ = comp.example_counted(i)
        assert f.shape[1] == 191 and np.isfinite(f).all() and len(toks) == 1 and toks[0] in tokens
        assert comp.labels(toks) == [tokens.index(toks[0]) + 1]
        kinds.add(kind)
    assert kinds == {"single", "single+strong"}
    f1, t1, k1, _ = comp.example_counted(7)
    f2, t2, k2, _ = KComposer(clips, tokens, 600, seed=0).example_counted(7)
    assert t1 == t2 and k1 == k2 and np.array_equal(f1, f2)                # deterministic per example number
    with pytest.raises(ForbiddenClipError):
        KComposer(clips, tokens, 600, seed=0, forbidden_keys={"P2_b"})


# ------------------------------------------------------------------ loading the stage-D encoder (K1)
def test_encoder_from_stage_d_file_with_new_output_layer(tmp_path):
    import torch
    import k_train_run as K
    from rumooz_ml.psl_sent.model import SignCTC
    kw = {"d_model": 32, "n_layers": 2, "n_heads": 2, "ff": 64}
    torch.manual_seed(123)
    old = SignCTC(10, **kw)
    path = tmp_path / "model.pt"
    torch.save({"state_dict": old.state_dict(), "tokens": [f"w{i}" for i in range(10)], "settings": {"name": "tiny"},
                "model_kwargs": {"n_signs": 10, **kw}}, path)
    new, info = K.encoder_from(path, 52, seed=0)
    assert new.ctc_head.weight.shape == (53, 32)
    osd, nsd = old.state_dict(), new.state_dict()
    enc = [k for k in osd if k.startswith("encoder.")]
    assert enc and all(torch.equal(osd[k], nsd[k]) for k in enc)
    assert info["encoder_tensors_loaded"] == len(enc)
    assert set(info["not_loaded"]) == {k for k in osd if not k.startswith("encoder.")}
    new2, _ = K.encoder_from(path, 52, seed=0)
    assert torch.equal(new.ctc_head.weight, new2.ctc_head.weight)          # the new layer is seeded
    x = torch.randn(2, 30, 191)
    logits, ol = new.eval()(x, torch.tensor([30, 20]))
    assert logits.shape[-1] == 53 and torch.isfinite(logits).all()
    # a file of another architecture is refused (strict load)
    torch.save({"state_dict": SignCTC(10, d_model=64, n_layers=2, n_heads=2, ff=64).state_dict(), "tokens": [],
                "settings": {}, "model_kwargs": {"n_signs": 10, **kw}}, tmp_path / "bad.pt")
    with pytest.raises(RuntimeError):
        K.encoder_from(tmp_path / "bad.pt", 52, seed=0)
