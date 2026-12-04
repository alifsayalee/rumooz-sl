"""Stage D (PSL_SENTENCE_PLAN.md, Addenda 15 and 16): word mapping, test signers, the grown sign list, arms D0 / D1
/ D2, the leak rule for test signers, test 9 and the stage-D scripts, on the synthetic stage-B / C world of
tests/test_psl_sent_b_core.py and tests/test_psl_sent_c_core.py plus a synthetic W34 / WLPSL set. The last tests run
tiny CPU trainings (smoke model, a few steps)."""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CORE = _load(ROOT / "tests/test_psl_sent_b_core.py", "b_core_for_d_tests")
CTEST = _load(ROOT / "tests/test_psl_sent_c_core.py", "c_core_for_d_tests")

from rumooz_ml.psl_sent.b_data import (BanRuns, BGuard, ForbiddenClipError, banned_runs, pack_columns, read_cslr,  # noqa: E402
                                       sha256_file)
from rumooz_ml.psl_sent.d_compose import (MIN_SHORT_FRAMES, REAL_KINDS, SPEED_KINDS, STRONG_KINDS,  # noqa: E402
                                          DComposer, build_test9, draw_r, shorten)
from rumooz_ml.psl_sent.d_data import (W34_PREFIX, base_index, check_d_vocab, extra_forbidden, extra_rows,  # noqa: E402
                                       map_word, read_words, signer_id, split_signers, wlpsl_findings)
from rumooz_ml.psl_sent.features import PointSeq  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack  # noqa: E402

CS = read_cslr(ROOT)
W34_WORDS = ("mother", "father", "go", "eat", "grandfather")     # grandfather: no entry in the synthetic list -> own
TEST_ONLY_WORD = "book"                                          # W34 clips of test signers only
PERSONS = [f"Person_{i:03d}" for i in range(1, 13)]


def _save_points(path: Path, xy75: np.ndarray, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    lm = np.concatenate([xy75, np.zeros(xy75.shape[:2] + (1,), np.float32)], axis=-1)
    np.savez(path, lm=lm, meta=np.asarray(json.dumps(meta)))


def _write_pools(d: Path, vocab: Path, pack: Path, seeds, sentences):
    d.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        doc = {"vocab_sha256": sha256_file(vocab), "pack_sha256": sha256_file(pack), "seed": seed,
               "n": len(sentences), "seconds": 0.0, "counts": {"kept": len(sentences)},
               "sentences": [list(s) for s in sentences]}
        with gzip.GzipFile(d / f"b_pool_seed{seed}.json.gz", "wb", mtime=0) as f:
            f.write(json.dumps(doc).encode("utf-8"))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dworld")
    pack, vocab, folds = CORE.synth_world(tmp)
    CTEST.write_pieces(tmp / "pieces.csv", pack)
    _write_pools(tmp / "d_pools", vocab, pack, (2, 3, 4), CORE.POOL)
    sp = split_signers(PERSONS)
    w34 = tmp / "w34"
    meta = {"fps": 25.0, "width": 1, "height": 1}
    for k, p in enumerate(PERSONS):
        words = W34_WORDS + ((TEST_ONLY_WORD,) if p in sp["test"] else ())
        for j, w in enumerate(words):
            for n in (1, 2):
                xy = CORE.synth_video([(6 + n, 20 + j)], t=30 + n)
                _save_points(w34 / w / f"{p}_sample_{n:02d}.npz", xy, dict(meta, word=w, signer_id=f"w34_{p}"))
    wl = tmp / "wlpsl"
    for w in ("eat", "zzz"):
        (tmp / "wlpsl_videos" / w).mkdir(parents=True, exist_ok=True)
        for n in (1, 2):
            _save_points(wl / w / f"{n}.npz", CORE.synth_video([(5, 18)], t=28), meta)
    files = {"words": tmp / "d_words.csv", "d_vocab": tmp / "d_vocab.json", "signers": tmp / "d_signers.json",
             "extra": tmp / "extra.npz"}
    prep = _load(ROOT / "scripts/psl_sent/d_prepare.py", "d_prepare_for_tests")
    assert prep.main(["--w34", str(w34), "--wlpsl-videos", str(tmp / "wlpsl_videos"), "--vocab", str(vocab),
                      "--out-words", str(files["words"]), "--out-vocab", str(files["d_vocab"]),
                      "--out-signers", str(files["signers"])]) == 0
    dp = _load(ROOT / "scripts/psl_sent/d_pack.py", "d_pack_for_tests")
    assert dp.main(["--w34", str(w34), "--wlpsl", str(wl), "--words", str(files["words"]), "--signers",
                    str(files["signers"]), "--out", str(files["extra"]), "--n-wlpsl", "4"]) == 0
    return dict(files, pack=pack, vocab=vocab, folds=folds, tmp=tmp, pieces=tmp / "pieces.csv", split=sp)


def _ns(w, **kw):
    d = dict(points=str(w["pack"]), extra=str(w["extra"]), vocab=str(w["vocab"]), d_vocab=str(w["d_vocab"]),
             words=str(w["words"]), signers=str(w["signers"]), folds_dir=str(w["folds"]), max_len=600,
             pool_dir=str(w["tmp"] / "pools"), d_pool_dir=str(w["tmp"] / "d_pools"), n_sentences=5,
             pieces=str(w["pieces"]))
    d.update(kw)
    return argparse.Namespace(**d)


_COMP = {}


def _comp(w, arm, seed=0):
    key = (arm, seed)
    if key not in _COMP:
        dtr = _load(ROOT / "scripts/psl_sent/d_train_run.py", f"d_train_run_for_comp_{arm}_{seed}")
        _COMP[key] = dtr.build(_ns(w), arm, seed)[0]
    return _COMP[key]


# ------------------------------------------------------------------ D.2 and D.3
def test_word_mapping_rule():
    toks = ["free (at liberty)", "free [verbs]", "i", "i (me)", "colour", "cslr:food", "old", "old (age)", "apple"]
    b = base_index(toks)
    assert map_word("w34", "apple", b)["kind"] == "shared"
    assert map_word("w34", "free", b)["token"] == "free (at liberty)"          # square brackets are not removed
    assert map_word("w34", "color", b)["token"] == "colour"                    # alias
    assert map_word("w34", "food", b)["token"] == "cslr:food"                  # the cslr: prefix is dropped
    for w in ("i", "old", "grandfather"):
        r = map_word("w34", w, b)
        assert r["kind"] == "own" and r["token"] == W34_PREFIX + w
    assert map_word("wlpsl", "old", b)["kind"] == "left_out" and map_word("wlpsl", "zzz", b)["token"] == ""
    real = ROOT / "configs/psl_sent/d_words.csv"
    if real.exists():
        import csv
        rows = list(csv.DictReader(open(real, encoding="utf-8")))
        assert sum(r["source_set"] == "w34" for r in rows) == 81 and sum(r["source_set"] == "wlpsl" for r in rows) == 31


def test_signer_split_reproducible_and_person_009_training(world):
    a = split_signers(PERSONS)
    b = split_signers(list(reversed(PERSONS)) + PERSONS[:3])
    assert a == b and "Person_009" in a["training"] and "Person_009" not in a["test"]
    assert len(a["test"]) == 8 and not set(a["test"]) & set(a["training"])
    assert sorted(a["test"] + a["training"]) == PERSONS
    perm = np.random.default_rng(20261204).permutation(11)
    others = [p for p in PERSONS if p != "Person_009"]
    assert a["test"] == [others[i] for i in perm[:8]]
    real = ROOT / "configs/psl_sent/d_signers.json"
    if real.exists():
        sp = json.loads(real.read_text(encoding="utf-8"))
        again = split_signers(sp["clips_per_signer"])
        assert again["test"] == sp["test"] and again["training"] == sp["training"]
        assert "Person_009" in sp["training"] and len(sp["test"]) == 8 and sp["n_persons"] == 34
        assert sp["clips_per_signer"]["Person_009"] == 1185 and sum(sp["clips_per_signer"].values()) == 4087


def test_sign_list_keeps_old_indices(world):
    b = json.loads(Path(world["vocab"]).read_text(encoding="utf-8"))["tokens"]
    d = json.loads(Path(world["d_vocab"]).read_text(encoding="utf-8"))
    assert d["tokens"][:len(b)] == b and d["tokens"][len(b):] == ["w34:grandfather"]
    assert check_d_vocab(d["tokens"], b) == [] and check_d_vocab(["x"] + b, b)
    rb, rd = ROOT / "configs/psl_sent/b_vocab.json", ROOT / "configs/psl_sent/d_vocab.json"
    if rd.exists():
        bt = json.loads(rb.read_text(encoding="utf-8"))["tokens"]
        dd = json.loads(rd.read_text(encoding="utf-8"))
        assert dd["tokens"][:len(bt)] == bt and check_d_vocab(dd["tokens"], bt) == []
        assert all(t.startswith(W34_PREFIX) for t in dd["tokens"][len(bt):])
        assert dd["stage_d"]["base_vocab_sha256"] == sha256_file(rb)


# ------------------------------------------------------------------ leak rule
def test_no_test_signer_clip_can_be_drawn(world):
    test = {signer_id(p) for p in world["split"]["test"]}
    for arm in ("D0", "D1", "D2"):
        comp = _comp(world, arm)
        assert comp.w34 and not {s for by in comp.w34.values() for s in by} & test
        assert TEST_ONLY_WORD not in comp.w34                         # its clips are all of test signers
        seen = set()
        orig = comp._clip_for

        def spy(rng, t, single, _o=orig):
            c, f = _o(rng, t, single)
            if f:
                seen.add(c.signer)
                assert c.signer not in test and c.key.startswith("w34/")
            return c, f
        comp._clip_for = spy
        try:
            for i in range(700):
                comp.example(i)
            rng = np.random.default_rng(3)
            for _ in range(3000):
                for t in comp.w34:
                    spy(rng, t, bool(rng.random() < 0.5))
        finally:
            del comp._clip_for
        assert seen and not seen & test
    # handing a test-signer clip to the composer is refused; so is reading it through the run's guard
    comp = _comp(world, "D0")
    pk = PointsPack(world["extra"])
    rows = extra_rows(pack_columns(world["extra"]))
    sp = json.loads(Path(world["signers"]).read_text(encoding="utf-8"))
    why = extra_forbidden(rows, sp)
    tkey = next(r["key"] for r in rows if r["signer"] in test)
    assert all(k in why for k in (r["key"] for r in rows if r["signer"] in test or r["source"] == "wlpsl"))
    from rumooz_ml.psl_sent.pack import prepare
    bad = prepare(pk.raw(tkey))
    w34 = {t: {s: list(v) for s, v in by.items()} for t, by in comp.w34.items()}
    w34["mother"][bad.signer] = [bad]
    tight = {c.key: None for by in w34.values() for v in by.values() for c in v}
    with pytest.raises(ForbiddenClipError):
        DComposer("D0", comp.clips, comp.tight, CORE.POOL, comp.ban, list(comp.tidx), 600, 0, comp.real,
                  comp.real_labels, [p for v in comp.pieces.values() for p in v], [], w34, tight,
                  test_signers=[signer_id(p) for p in sp["test"]])
    guarded = PointsPack(world["extra"], guard=BGuard(why, why))
    with pytest.raises(ForbiddenClipError):
        guarded.raw(tkey)


# ------------------------------------------------------------------ D0: replacement, w34 outputs
def test_w34_replacement_rate(world):
    comp = _comp(world, "D0")
    rng = np.random.default_rng(11)
    n = 4000
    for t, want in (("mother", 0.5), ("father", 0.5)):
        share = sum(comp._clip_for(rng, t, False)[1] for _ in range(n)) / n
        assert abs(share - want) < 0.04, (t, share)
    for t in ("pen", "house", TEST_ONLY_WORD):                 # no W34 training clip -> never W34
        assert t in comp.multi and not any(comp._clip_for(rng, t, False)[1] for _ in range(n))
    assert all(comp._clip_for(rng, "w34:grandfather", True)[1] for _ in range(200))     # own output: always W34
    single = sum(comp._clip_for(rng, "mother", True)[1] for _ in range(n)) / n
    assert abs(single - 0.5) < 0.04


def test_w34_outputs_never_in_written_sentences(world):
    comp = _comp(world, "D1")
    kinds_with_own = set()
    for i in range(1500):
        _, toks, kind = comp.example(i)
        own = [t for t in toks if t.startswith(W34_PREFIX)]
        if own:
            kinds_with_own.add(kind.split("+")[0])
    assert kinds_with_own and kinds_with_own <= {"single", "random"}
    assert "w34:grandfather" in comp.single_tokens and "w34:grandfather" in comp.random_tokens
    assert "w34:grandfather" not in comp.multi_lemmas                    # real_plus never draws it
    with pytest.raises(ValueError):
        DComposer("D0", comp.clips, comp.tight, list(CORE.POOL) + [("mother", "w34:grandfather")], comp.ban,
                  list(comp.tidx), 600, 0, comp.real, comp.real_labels, [p for v in comp.pieces.values() for p in v],
                  [], {}, {}, test_signers=[])


# ------------------------------------------------------------------ D1 and D2
def test_d1_strong_variation_about_half_never_on_real_kinds(world):
    for arm in ("D1", "D2"):
        comp = _comp(world, arm)
        kinds = [comp.example(i)[2] for i in range(1500)]
        base = [k.split("+")[0] for k in kinds]
        st = [k for k in kinds if k.endswith("+strong")]
        n_st = sum(1 for b in base if b in STRONG_KINDS)
        assert abs(len(st) / n_st - 0.5) < 0.05, (arm, len(st), n_st)
        assert not [k for k in st if k.split("+")[0] in REAL_KINDS]
        assert any(b in REAL_KINDS for b in base)
    d0 = [_comp(world, "D0").example(i)[2] for i in range(600)]
    assert not [k for k in d0 if "+strong" in k]


def test_d2_sentence_speed(world):
    rng = np.random.default_rng(0)
    rs = np.array([draw_r(rng) for _ in range(20000)])
    assert rs.min() >= 0.25 and rs.max() <= 1.0 and abs(float(np.median(rs)) - 0.5) < 0.02
    seq = PointSeq(np.random.default_rng(1).normal(size=(40, 49, 2)).astype(np.float32), np.ones((40, 49), bool))
    assert len(shorten(seq, 0.5)) == 20 and len(shorten(seq, 0.01)) == MIN_SHORT_FRAMES
    assert len(shorten(PointSeq(seq.xy[:4], seq.found[:4]), 0.25)) == 4      # never lengthened
    assert len(shorten(seq, 1.0)) == 40
    d1, d2 = _comp(world, "D1"), _comp(world, "D2")
    # kind single and piece_seq (real pieces only): the same random stream gives the same frames in D1 and D2
    for i in range(40):
        a, ta = d1._stitched(np.random.default_rng([5, i]), "single")
        b, tb = d2._stitched(np.random.default_rng([5, i]), "single")
        assert ta == tb and np.array_equal(a.xy, b.xy)
        a, ta = d1._piece_seq_example(np.random.default_rng([6, i]))
        b, tb = d2._piece_seq_example(np.random.default_rng([6, i]))
        assert ta == tb and np.array_equal(a.xy, b.xy)
    # written / random: every clip shortened once; piece_mix: every clip that is not a real piece, never a piece
    calls = {"short": 0, "pieces": 0}
    o_short, o_piece = d2._short, d2._draw_piece

    def short(rng, part):
        calls["short"] += 1
        out = o_short(rng, part)
        assert len(out) >= min(MIN_SHORT_FRAMES, len(part)) and len(out) <= len(part)
        return out

    def piece(rng, w):
        calls["pieces"] += 1
        return o_piece(rng, w)
    d2._short, d2._draw_piece = short, piece
    d2.r_log = []
    try:
        for i in range(60):
            for kind in ("written", "random"):
                calls.update(short=0, pieces=0)
                _, toks = d2._stitched(np.random.default_rng([7, i]), kind)
                assert calls["short"] == len(toks) and kind in SPEED_KINDS
            calls.update(short=0, pieces=0)
            _, toks = d2._piece_mix_example(np.random.default_rng([8, i]))
            assert calls["short"] + calls["pieces"] == len(toks)
            calls.update(short=0, pieces=0)
            d2._stitched(np.random.default_rng([9, i]), "single")
            d2._piece_seq_example(np.random.default_rng([9, i]))
            assert calls["short"] == 0
    finally:
        del d2._short, d2._draw_piece
    assert d2.r_log and all(after >= min(MIN_SHORT_FRAMES, before) for _, before, after in d2.r_log)
    assert d1.r_log is None or d1.r_log == []


# ------------------------------------------------------------------ test 9, WLPSL check
def test_test9_one_signer_each_and_reproducible(world):
    dtr = _load(ROOT / "scripts/psl_sent/d_train_run.py", "d_train_run_for_t9")
    sp = json.loads(Path(world["signers"]).read_text(encoding="utf-8"))
    words = read_words(world["words"])
    a = [x for x in dtr.d_test_items(str(world["extra"]), words, sp) if x["test"] == "test9"]
    b = [x for x in dtr.d_test_items(str(world["extra"]), words, sp) if x["test"] == "test9"]
    assert len(a) == 300
    test = {signer_id(p) for p in sp["test"]}
    ban = BanRuns(banned_runs(CS))
    for x, y in zip(a, b):
        assert x["id"] == y["id"] and x["ref"] == y["ref"] and np.array_equal(x["feats"], y["feats"])
        keys = x["id"].split(":", 2)[2].split("+")
        persons = {k.rsplit("/", 1)[1].split("_sample")[0] for k in keys}
        assert len(persons) == 1 and signer_id(persons.pop()) == x["signer"] and x["signer"] in test
        assert 2 <= len(x["ref"]) <= 4 and len(set(x["ref"])) == len(x["ref"]) and ban.find(x["ref"]) is None
    items = dtr.d_test_items(str(world["extra"]), words, sp)
    t7 = [x for x in items if x["test"] == "test7"]
    assert len(t7) == 8 * (len(W34_WORDS) + 1) * 2 and all(x["signer"] in test for x in t7)
    t8 = [x for x in items if x["test"] == "test8"]
    assert len(t8) == 2 and all(x["ref"] == ["eat"] for x in t8)              # zzz has no entry: left out
    assert build_test9({}, {}, ban) == []


def test_wlpsl_findings():
    cols = {"key": np.array(["dict/a#r1", "hfad/x"]), "src_path": np.array(["a.npz", "b.npz"]),
            "src_sha256": np.array(["h1", "h2"])}
    assert wlpsl_findings(cols, {"h9"}, []) == []
    assert wlpsl_findings(cols, {"h2"}, []) and wlpsl_findings(dict(cols, src_path=np.array(["x/WLPSL/a.npz", "b"])),
                                                               set(), [])


# ------------------------------------------------------------------ tiny end-to-end runs (torch, CPU)
def _args(w, out, arm, steps=2):
    return ["--arm", arm, "--seed", "0", "--steps", str(steps), "--batch", "4", "--max-len", "400", "--workers", "0",
            "--device", "cpu", "--threads", "2", "--smoke-model", "--points", str(w["pack"]), "--extra", str(w["extra"]),
            "--vocab", str(w["vocab"]), "--d-vocab", str(w["d_vocab"]), "--words", str(w["words"]),
            "--signers", str(w["signers"]), "--folds-dir", str(w["folds"]), "--pool-dir", str(w["tmp"] / "pools"),
            "--d-pool-dir", str(w["tmp"] / "d_pools"), "--out", str(out), "--log-every", "1", "--n-sentences", "5",
            "--pieces", str(w["pieces"]), "--diag-examples", "30"]


def test_tiny_d_runs_scorer_eval_and_grid(world, capsys):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)
    dtr = _load(ROOT / "scripts/psl_sent/d_train_run.py", "d_train_run_for_e2e")
    runs = world["tmp"] / "runs"
    for arm in ("D0", "D1", "D2"):
        assert dtr.main(_args(world, runs / f"{arm}_ALL_seed0_t", arm)) == 0
        d = runs / f"{arm}_ALL_seed0_t"
        st = json.loads((d / "settings.json").read_text(encoding="utf-8"))
        assert st["stage"] == "D" and st["n_sentence_lists"] == 4 and st["n_sentences_total"] == 20
        assert st["decoded_per_test"] == {"test2": 14, "test3": 4, "test4": 2, "test5": 5, "test6": 300,
                                          "test7": 96, "test8": 2, "test9": 300}
        assert st["data"]["wlpsl_findings"] == [] and not st["test8_dropped"]
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=True)
        assert ck["tokens"][-1] == "w34:grandfather" and ck["model_kwargs"]["n_signs"] == len(ck["tokens"])
    # refusals: a d_vocab that reorders the old list; a missing sentence list
    bad = json.loads(Path(world["d_vocab"]).read_text(encoding="utf-8"))
    bad["tokens"] = bad["tokens"][1:] + bad["tokens"][:1]
    (world["tmp"] / "bad_vocab.json").write_text(json.dumps(bad), encoding="utf-8")
    a = _args(world, runs / "bad", "D0")
    a[a.index("--d-vocab") + 1] = str(world["tmp"] / "bad_vocab.json")
    assert dtr.main(a) == 2 and not (runs / "bad").exists()
    a = _args(world, runs / "bad", "D0")
    a[a.index("--d-pool-dir") + 1] = str(world["tmp"] / "nowhere")
    assert dtr.main(a) == 2 and not (runs / "bad").exists()
    # the scorer
    sc = _load(ROOT / "scripts/psl_sent/d_score_runs.py", "d_score_runs_for_tests")
    assert sc.main(["--runs", str(runs), "--out", str(world["tmp"] / "score")]) == 2
    # the saved-model evaluation (also the base line path)
    ev = _load(ROOT / "scripts/psl_sent/d_eval_saved.py", "d_eval_saved_for_tests")
    summ = world["tmp"] / "base.json"
    assert ev.main(["--runs", str(runs), "--models", "D1_ALL_seed0_t", "--points", str(world["pack"]), "--extra",
                    str(world["extra"]), "--words", str(world["words"]), "--signers", str(world["signers"]),
                    "--summary", str(summ)]) == 0
    base = json.loads(summ.read_text(encoding="utf-8"))
    assert base["test7"]["all"]["clips"] == 96 and base["test9"]["sequences"] == 300 and base["test3"]["clips"] == 4
    assert base["test3_same_as_stored"]["same"] == 4                    # same answers as the run's own decoding
    rows = [json.loads(x) for x in (runs / "D1_ALL_seed0_t" / "decoded.jsonl").read_text(encoding="utf-8").splitlines()]
    t7 = {r["id"]: r["hyp"] for r in rows if r["test"] == "test7"}
    assert sc.score_d_tests(rows)["test7"]["all"]["exact"] == base["test7"]["all"]["exact"]
    assert len(t7) == 96
    assert sc.main(["--runs", str(runs), "--out", str(world["tmp"] / "score"), "--allow-smoke", "--baseline",
                    str(summ)]) == 0
    res = json.loads((world["tmp"] / "score" / "results.json").read_text(encoding="utf-8"))
    assert set(res["runs"]) == {"D0_ALL_seed0_t", "D1_ALL_seed0_t", "D2_ALL_seed0_t"}
    r = res["runs"]["D2_ALL_seed0_t"]
    assert r["test7"]["all"]["clips"] == 96 and r["test6"]["sequences"] == 300 and r["test3"]["clips"] == 4
    assert r["test7"]["shared"]["clips"] + r["test7"]["own"]["clips"] == 96
    # the grid: parsing, slots, one run through the queue (in this process)
    g = _load(ROOT / "scripts/psl_sent/d_run_grid.py", "d_run_grid_for_tests")
    assert g.parse_item("D1:ALL:0:110632:8N") == ("D1", "ALL", 0, 110632, "8N")
    for s in ("D3:ALL:0:5:x", "D1:R1:0:5:x", "D1:ALL:0:5"):
        with pytest.raises(ValueError):
            g.parse_item(s)
    items = [g.parse_item(s) for s in ("D1:ALL:0:8:8N", "D0:ALL:0:2:2N", "D1:ALL:0:2:2N", "D2:ALL:0:2:2N", "D0:ALL:0:4:4N")]
    q = g.slot_queues(items, [0, 1])
    assert list(q[0]) == items[:1] and list(q[1]) == items[1:]
    assert list(g.slot_queues(items, [None])[None]) == items
    calls = []

    class Done:
        def __init__(self, rc):
            self.returncode = rc

    def fake_run(cmd, env=None, stdout=None, stderr=None):
        args = cmd[cmd.index(str(g.HERE / "d_train_run.py")) + 1:]
        calls.append(args[args.index("--out") + 1])
        return Done(dtr.main(args + ["--threads", "2", "--diag-examples", "10"]))
    g.subprocess.run = fake_run
    common = ["--points", str(world["pack"]), "--extra", str(world["extra"]), "--vocab", str(world["vocab"]),
              "--d-vocab", str(world["d_vocab"]), "--words", str(world["words"]), "--signers", str(world["signers"]),
              "--folds-dir", str(world["folds"]), "--pool-dir", str(world["tmp"] / "pools"),
              "--d-pool-dir", str(world["tmp"] / "d_pools"), "--n-sentences", "5", "--pieces", str(world["pieces"]),
              "--gpus", "0", "--workers-per-run", "0", "--batch", "4", "--max-len", "400", "--smoke-model",
              "--out", str(world["tmp"] / "grid")]
    assert g.main(["D2:ALL:0:2:2N"] + common) == 0
    assert [Path(c).name for c in calls] == ["D2_ALL_seed0_2N"]
    assert g.main(["D2:ALL:0:2:2N"] + common) == 0 and len(calls) == 1          # resumable
