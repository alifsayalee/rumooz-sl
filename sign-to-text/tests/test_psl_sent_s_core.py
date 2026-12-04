"""Stage S (PSL_SENTENCE_PLAN.md, Addendum 21): the T / U / X split, the leak rule (no U, X or unusable psl.org.pk
clip can reach training, in either run), the sent_real share of run S1, --init, and the stage-S scripts, on a
synthetic world built like the stage-D test world (tests/test_psl_sent_d_core.py) with more psl.org.pk sentences.
The last test runs tiny CPU trainings (a 2-layer model as the init model, a few steps)."""
from __future__ import annotations

import argparse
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


CORE = _load(ROOT / "tests/test_psl_sent_b_core.py", "b_core_for_s_tests")
CTEST = _load(ROOT / "tests/test_psl_sent_c_core.py", "c_core_for_s_tests")
DTEST = _load(ROOT / "tests/test_psl_sent_d_core.py", "d_core_for_s_tests")

from rumooz_ml.psl_sent.b_data import (BGuard, ForbiddenClipError, forbidden_for_run, pack_columns,  # noqa: E402
                                       read_cslr)
from rumooz_ml.psl_sent.b_packing import StreamingPackWriter  # noqa: E402
from rumooz_ml.psl_sent.c_compose import ALL  # noqa: E402
from rumooz_ml.psl_sent.d_compose import DComposer  # noqa: E402
from rumooz_ml.psl_sent.d_data import split_signers  # noqa: E402
from rumooz_ml.psl_sent.pack import Clip, PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.s_compose import P_SENT_REAL_OF_WRITTEN, SENT_REAL, SComposer  # noqa: E402
from rumooz_ml.psl_sent.s_data import (fesf_clips, keys_of, label_of, make_split, read_gloss,  # noqa: E402
                                       sentence_of_key, split_groups, twin_ids)

CS = read_cslr(ROOT)
# the synthetic draft: X twins 4266, 4290; usable 5001..5020 (5001 / 5002 the same draft); unusable 5100..5102
DRAFT = {"4266": "?what; you; hungry", "4290": "you; tv; see",
         "5001": "mother; eat", "5002": "mother; eat", "5003": "father; eat", "5004": "book; pen", "5005": "house; go",
         "5006": "school; go", "5007": "door; mother", "5008": "water; father", "5009": "pen; book", "5010": "go; house",
         "5011": "mother; father; eat", "5012": "book; pen; house", "5013": "school; go; door",
         "5014": "water; mother; go", "5015": "father; book; eat", "5016": "pen; house; school",
         "5017": "door; water; mother", "5018": "go; father; pen", "5019": "eat; book; door", "5020": "house; school; water",
         "5100": "go; ?away", "5101": "slow; ~please", "5102": "mother; father; ?~please"}
TWINS_CSV = ("sentence_no,cslr_english,fesf_word_id,fesf_english,score,runner_up,check,used\n"
             "12,Are you hungry?,4266,are you hungry?,1.0,x,,1\n"
             "7,Do you want to watch the TV?,4290,Do you like to watch TV?,0.5,x,,0\n"
             "2,Did you eat?,5003,Did you eat?,0.25,x,weak,0\n")


def synth_world_s(tmp: Path, n_cslr=5):
    """tests/test_psl_sent_b_core.synth_world with the psl.org.pk sentences of DRAFT (2 repetitions each)."""
    lemmas = sorted({t for s in CS.values() for t in s.tokens if not t.startswith("cslr:")} | set(CORE.EXTRA)
                    | {"water", "door", "school", "house", "go", "pen", "book"})
    w = StreamingPackWriter(tmp / "bpack.npz", tmp / "work")

    def add(key, source, xy, lemma="", label="", group="", rep=0, person="psl_dict"):
        t = len(xy)
        w.add(xy, np.ones((t, 33), np.float32), np.arange(t) * 40.0, key=key, signer=person, gloss=lemma,
              src_path=key, fps=25.0, width=1, height=1, sign_start=2, sign_end=t - 3, segment_ok=True, source=source,
              label=label, lemma=lemma, group=group, repetition=rep, flags="", file_start=0, file_end=t - 1,
              src_sha256="x")

    for i, lem in enumerate(lemmas):
        for rep in (1, 2):
            add(f"dict/c/{i}-x#r{rep}", "dict", CORE.synth_video([(8, 22)], t=30 + i % 5), lem, group=f"dict/c/{i}-x",
                rep=rep)
        add(f"person205/pk-hfad-1_{i}", "hfad", CORE.synth_video([(6, 20)], t=28), lem, group=f"hfad:{i}",
            person="person205")
    for no, s in sorted(CS.items()):
        for k in range(n_cslr):
            add(f"cslr/S{no}{k:02d}", "cslr", CORE.synth_video([(5, 60)], t=70 + k), label=json.dumps(list(s.tokens)),
                group=f"cslr:{no}", person="unknown")
    for j, wid in enumerate(sorted(DRAFT, key=int)):
        for rep in (1, 2):
            add(f"fesf/{wid}-x#r{rep}", "fesf", CORE.synth_video([(5, 40 + j)], t=60 + j), label=json.dumps(["you"]),
                group=f"fesf:{wid}", rep=rep, person="unknown")
    for g in ("a", "b"):
        add(f"hfad_m1/pk-hfad-1_s{g}", "hfad_sentence", CORE.synth_video([(5, 40)], t=50),
            label=json.dumps(["you", "go"]), group=f"hfad:s{g}", person="hfad_m1")
    w.close({"test": True, "index_sha256": "synthetic-index"})
    cslr_only = sorted({t for s in CS.values() for t in s.tokens if t.startswith("cslr:")})
    vocab = tmp / "b_vocab.json"
    vocab.write_text(json.dumps({"tokens": lemmas + cslr_only, "index_sha256": "synthetic-index",
                                 "freeze_gate": {"passed": True}}), encoding="utf-8")
    mtl = _load(ROOT / "scripts/psl_sent/b_make_test_lists.py", "b_make_test_lists_for_s_tests")
    assert mtl.main(["--pack", str(tmp / "bpack.npz"), "--out", str(tmp / "folds"), "--vocab", str(vocab),
                     "--twins", str(tmp / "twins.csv")]) == 0
    CORE.write_pools(tmp / "pools", vocab, tmp / "bpack.npz")
    return tmp / "bpack.npz", vocab, tmp / "folds"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sworld")
    pack, vocab, folds = synth_world_s(tmp)
    CTEST.write_pieces(tmp / "pieces.csv", pack)
    DTEST._write_pools(tmp / "d_pools", vocab, pack, (2, 3, 4), CORE.POOL)
    sp = split_signers(DTEST.PERSONS)
    w34 = tmp / "w34"
    meta = {"fps": 25.0, "width": 1, "height": 1}
    for p in DTEST.PERSONS:
        words = DTEST.W34_WORDS + ((DTEST.TEST_ONLY_WORD,) if p in sp["test"] else ())
        for j, wd in enumerate(words):
            for n in (1, 2):
                xy = CORE.synth_video([(6 + n, 20 + j)], t=30 + n)
                DTEST._save_points(w34 / wd / f"{p}_sample_{n:02d}.npz", xy, dict(meta, word=wd, signer_id=f"w34_{p}"))
    wl = tmp / "wlpsl"
    for wd in ("eat", "zzz"):
        (tmp / "wlpsl_videos" / wd).mkdir(parents=True, exist_ok=True)
        for n in (1, 2):
            DTEST._save_points(wl / wd / f"{n}.npz", CORE.synth_video([(5, 18)], t=28), meta)
    files = {"words": tmp / "d_words.csv", "d_vocab": tmp / "d_vocab.json", "signers": tmp / "d_signers.json",
             "extra": tmp / "extra.npz"}
    prep = _load(ROOT / "scripts/psl_sent/d_prepare.py", "d_prepare_for_s_tests")
    assert prep.main(["--w34", str(w34), "--wlpsl-videos", str(tmp / "wlpsl_videos"), "--vocab", str(vocab),
                      "--out-words", str(files["words"]), "--out-vocab", str(files["d_vocab"]),
                      "--out-signers", str(files["signers"])]) == 0
    dp = _load(ROOT / "scripts/psl_sent/d_pack.py", "d_pack_for_s_tests")
    assert dp.main(["--w34", str(w34), "--wlpsl", str(wl), "--words", str(files["words"]), "--signers",
                    str(files["signers"]), "--out", str(files["extra"]), "--n-wlpsl", "4"]) == 0
    gloss = tmp / "gloss.tsv"
    gloss.write_text("# synthetic draft\n" + "".join(f"{k}\t{v}\n" for k, v in DRAFT.items()), encoding="utf-8")
    twins = tmp / "s_twins.csv"
    twins.write_text(TWINS_CSV, encoding="utf-8")
    sprep = _load(ROOT / "scripts/psl_sent/s_prepare.py", "s_prepare_for_tests")
    split = tmp / "s_split.json"
    assert sprep.main(["--gloss", str(gloss), "--twins", str(twins), "--vocab", str(files["d_vocab"]),
                       "--points", str(pack), "--out", str(split)]) == 0
    return dict(files, pack=pack, vocab=vocab, folds=folds, tmp=tmp, pieces=tmp / "pieces.csv", gloss=gloss,
                twins=twins, split=split)


def _ns(w, **kw):
    d = dict(points=str(w["pack"]), extra=str(w["extra"]), vocab=str(w["vocab"]), d_vocab=str(w["d_vocab"]),
             words=str(w["words"]), signers=str(w["signers"]), folds_dir=str(w["folds"]), max_len=600,
             pool_dir=str(w["tmp"] / "pools"), d_pool_dir=str(w["tmp"] / "d_pools"), n_sentences=5,
             pieces=str(w["pieces"]), split=str(w["split"]), gloss=str(w["gloss"]), twins=str(w["twins"]))
    d.update(kw)
    return argparse.Namespace(**d)


_COMP = {}
STR = _load(ROOT / "scripts/psl_sent/s_train_run.py", "s_train_run_for_tests")


def _comp(w, arm):
    if arm not in _COMP:
        _COMP[arm] = STR.build(_ns(w), arm, 0)[0]
    return _COMP[arm]


def _doc(w):
    return json.loads(Path(w["split"]).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ S.1: the split
def test_label_rule():
    assert label_of(["?what", "you", "hungry"]) == (("you", "hungry"), True, "usable")
    assert not label_of(["go", "?away"])[1]                          # one sign left
    assert not label_of(["slow", "~please"])[1]                      # a missing sign
    assert not label_of(["mother", "father", "?~please"])[1]         # an optional missing sign (S.1: 107 of 224)
    assert label_of(["mother", "father", "?~please"])[0] == ("mother", "father")


def test_split_deterministic_disjoint_same_draft_together(world):
    doc = _doc(world)
    g = split_groups(doc)
    assert set(g["X"]) == {"4266", "4290"}                           # 5003 has score 0.25, used 0: not a twin
    assert set(g["other"]) == {"5100", "5101", "5102"}
    assert len(g["U"]) + len(g["T"]) == 20 and g["U"] and g["T"]
    # 30 % per draft length (10 sentences each of length 2 and 3 -> 3 each)
    assert sorted(len(e["label"]) for e in g["U"].values()) == [2, 2, 2, 3, 3, 3]
    ids = [s["id"] for s in doc["sentences"]]
    assert len(ids) == len(set(ids))
    for a in ("T", "U", "X", "other"):
        for b in ("T", "U", "X", "other"):
            if a < b:
                assert not set(g[a]) & set(g[b]) and not keys_of(doc, a) & keys_of(doc, b)
    assert {"5001", "5002"} <= set(g["T"]) or {"5001", "5002"} <= set(g["U"])
    tokens = set(json.loads(Path(world["d_vocab"]).read_text(encoding="utf-8"))["tokens"])
    for s in doc["sentences"]:
        assert all(k.startswith(f"fesf/{s['id']}-") for k in s["clips"]) and len(s["clips"]) == 2
        if s["group"] != "other":
            assert s["label"] and all(t in tokens for t in s["label"])
    with np.load(world["pack"]) as z:
        clips = fesf_clips(z["key"], z["source"])
    again = make_split(read_gloss(world["gloss"]), sorted(tokens), twin_ids(world["twins"]), clips)
    assert [(s["id"], s["group"], s["label"], s["clips"]) for s in again["sentences"]] == \
        [(s["id"], s["group"], s["label"], s["clips"]) for s in doc["sentences"]]
    # a sign outside the sign list fails loudly
    with pytest.raises(ValueError):
        make_split([("9", ["mother", "zzzz"])], sorted(tokens), set(), {"9": ["fesf/9-x#r1"]})
    # a sentence with the same draft as a twin goes with the twin (test only)
    doc2 = make_split([("1", ["you", "go"]), ("2", ["you", "go"]), ("3", ["eat", "go"])], ["you", "go", "eat"], {"1"},
                      {"1": ["fesf/1-a"], "2": ["fesf/2-a"], "3": ["fesf/3-a"]})
    assert split_groups(doc2)["X"].keys() == {"1", "2"} and doc2["x_by_same_draft"] == ["2"]


def test_same_draft_groups_never_split_over_many_seeds():
    gl = [(str(i), ["a", "b"] if i % 3 else ["a", "c"]) for i in range(1, 30)] + \
         [(str(i), ["a", "b", f"t{i % 4}"]) for i in range(30, 60)]
    toks = ["a", "b", "c", "t0", "t1", "t2", "t3"]
    clips = {sid: [f"fesf/{sid}-x"] for sid, _ in gl}
    for seed in range(20):
        doc = make_split(gl, toks, set(), clips, seed=seed)
        by_label = {}
        for s in doc["sentences"]:
            by_label.setdefault(tuple(s["label"]), set()).add(s["group"])
        assert all(len(v) == 1 for v in by_label.values())


def test_real_split_file_if_present():
    p = ROOT / "configs/psl_sent/s_split.json"
    if not p.exists():
        pytest.skip("configs/psl_sent/s_split.json not made yet")
    doc = json.loads(p.read_text(encoding="utf-8"))
    c = doc["counts"]
    assert c["usable"] == 107 and c["T"]["sentences"] + c["U"]["sentences"] + c["X"]["sentences"] == 107
    assert c["T"]["sentences"] + c["U"]["sentences"] + c["X"]["sentences"] + c["other"]["sentences"] == 224
    assert sum(c[g]["clips"] for g in ("T", "U", "X", "other")) == 452
    tokens = set(json.loads((ROOT / "configs/psl_sent/d_vocab.json").read_text(encoding="utf-8"))["tokens"])
    g = split_groups(doc)
    for grp in ("T", "U", "X"):
        for e in g[grp].values():
            assert len(e["label"]) >= 2 and all(t in tokens for t in e["label"])
    labs = {}
    for s in doc["sentences"]:
        if s["group"] != "other":
            labs.setdefault(tuple(s["label"]), set()).add(s["group"])
    assert all(len(v) == 1 for v in labs.values())
    assert set(g["X"]) <= twin_ids(ROOT / "configs/psl_sent/fesf_cslr_twins.csv") | set(doc["x_by_same_draft"])
    gloss = read_gloss(ROOT / "data/manifests/fesf_sentence_gloss_draft_v1.tsv")
    clips = {s["id"]: s["clips"] for s in doc["sentences"] if s["clips"]}
    again = make_split(gloss, sorted(tokens), twin_ids(ROOT / "configs/psl_sent/fesf_cslr_twins.csv"), clips)
    assert [(s["id"], s["group"]) for s in again["sentences"]] == [(s["id"], s["group"]) for s in doc["sentences"]]


# ------------------------------------------------------------------ the leak rule
def test_guard_lets_exactly_the_t_clips_through(world):
    doc = _doc(world)
    cols = pack_columns(world["pack"])
    sets, t2, t5 = STR.CT.read_lists(_ns(world))
    why_d = forbidden_for_run(cols, "B1", ALL, sets, t2, t5)
    why = STR.s_forbidden(why_d, doc, cols)
    fesf = {str(k) for k, s in zip(cols["key"], cols["source"]) if str(s) == "fesf"}
    t = keys_of(doc, "T")
    assert t and t <= fesf and not t & set(why) and (fesf - t) <= set(why)
    assert set(why_d) - set(why) == t                                    # nothing else is let through
    pk = PointsPack(world["pack"], guard=BGuard(why, why))
    for k in sorted(t):
        pk.raw(k)
    for k in sorted(fesf - t):
        with pytest.raises(ForbiddenClipError):
            pk.raw(k)
    # stage D's guard (run S0) keeps every psl.org.pk clip out
    pk0 = PointsPack(world["pack"], guard=BGuard(why_d, why_d))
    for k in sorted(t)[:3]:
        with pytest.raises(ForbiddenClipError):
            pk0.raw(k)


def test_composer_refuses_any_clip_that_is_not_t(world):
    s1 = _comp(world, "S1")
    doc = _doc(world)
    g = split_groups(doc)
    pk = PointsPack(world["pack"])
    base = _comp(world, "S0")
    t_keys, t_ids = keys_of(doc, "T"), list(g["T"])
    good = {sid: list(cl) for sid, cl in s1.sent.items()}
    labels = dict(s1.sent_labels)
    for grp in ("U", "X", "other"):
        e = next(iter(g[grp].values()))
        bad = prepare(pk.raw(e["clips"][0]))
        sid = next(iter(good))
        with pytest.raises(ForbiddenClipError):           # a U / X / other clip filed under a T sentence
            SComposer(base, {**good, sid: good[sid] + [bad]}, labels, t_keys, t_ids, [])
        with pytest.raises(ForbiddenClipError):           # ... or under its own sentence
            SComposer(base, {**good, e["id"]: [bad]}, {**labels, e["id"]: ("mother", "eat")}, t_keys, t_ids, [])
        with pytest.raises(ForbiddenClipError):           # ... even if someone adds it to the T keys
            SComposer(base, {**good, e["id"]: [bad]}, {**labels, e["id"]: ("mother", "eat")},
                      t_keys | {bad.key}, t_ids, [])
    k0 = next(iter(t_keys))
    with pytest.raises(ForbiddenClipError):               # a T clip on the forbidden list
        SComposer(base, good, labels, t_keys, t_ids, [k0])
    with pytest.raises(ValueError):                       # only on an arm-D1 DComposer
        SComposer(object(), good, labels, t_keys, t_ids, [])
    assert isinstance(base, DComposer) and base.arm == "D1" and s1.arm == "S1"


def test_no_u_x_or_other_clip_is_ever_drawn(world, monkeypatch):
    """Draw thousands of examples from both runs and record the key of EVERY clip whose points are read."""
    doc = _doc(world)
    t = keys_of(doc, "T")
    seen = []
    orig = Clip.seq

    def spy(self):
        seen.append(self.key)
        return orig.fget(self)
    monkeypatch.setattr(Clip, "seq", property(spy))
    kinds = {}
    for arm, n in (("S0", 1500), ("S1", 3000)):
        comp = _comp(world, arm)
        seen.clear()
        ks = {}
        for i in range(n):
            k = comp.example(i)[2]
            ks[k] = ks.get(k, 0) + 1
        fesf = {k for k in seen if k.startswith("fesf/")}
        assert seen
        if arm == "S0":
            assert not fesf and not [k for k in ks if k.startswith(SENT_REAL)]
        else:
            assert fesf and fesf <= t, sorted(fesf - t)[:3]
            assert {sentence_of_key(k) for k in fesf} <= set(split_groups(doc)["T"])
        kinds[arm] = ks
        # nothing of the held-out kinds: no WLPSL, no test-signer W34 clip
        assert not [k for k in seen if k.startswith("wlpsl/")]
    assert kinds["S1"].get("sent_real", 0) + kinds["S1"].get("sent_real+strong", 0) > 150
    # the pools themselves hold no psl.org.pk clip but the T clips
    s1 = _comp(world, "S1")
    pools = [c.key for v in s1.clips.values() for c in v] + [c.key for v in s1.multi.values() for c in v]
    pools += [c.key for by in s1.w34.values() for v in by.values() for c in v]
    pools += [c.key for v in s1.real.values() for c in v] + list(s1.piece_clips)
    assert not [k for k in pools if k.startswith("fesf/")]
    assert {c.key for v in s1.sent.values() for c in v} == t


# ------------------------------------------------------------------ S.2: the share of sent_real
def test_sent_real_share_taken_from_written(world):
    s0, s1 = _comp(world, "S0"), _comp(world, "S1")
    n = 60000
    def shares(comp):
        rng = np.random.default_rng(123)
        c = {}
        for _ in range(n):
            k = comp.choose_kind(rng)
            c[k] = c.get(k, 0) + 1
        return {k: v / n for k, v in c.items()}
    a, b = shares(s0), shares(s1)
    assert SENT_REAL not in a and abs(P_SENT_REAL_OF_WRITTEN - 0.10 / 0.18) < 1e-9
    assert abs(b[SENT_REAL] - 0.10) < 0.006 and abs(a["written"] - 0.18) < 0.006 and abs(b["written"] - 0.08) < 0.006
    assert abs((a["written"] - b["written"]) - b[SENT_REAL]) < 0.006
    for k in ("real", "piece_seq", "piece_mix", "single", "random"):
        assert abs(a[k] - b[k]) < 0.006, k
    # sent_real examples: whole T clips with their draft labels; about half varied strongly
    kinds = [s1.example(i) for i in range(2500)]
    sr = [(f, toks, k) for f, toks, k in kinds if k.startswith(SENT_REAL)]
    labels = {tuple(v) for v in s1.sent_labels.values()}
    assert sr and all(tuple(toks) in labels for _, toks, _ in sr)
    st = sum(1 for _, _, k in sr if k.endswith("+strong"))
    assert 0.35 < st / len(sr) < 0.65
    rng = np.random.default_rng(5)
    seq, toks, key = s1._sent_real(rng)
    sid = sentence_of_key(key)
    clip = next(c for c in s1.sent[sid] if c.key == key)
    assert key in keys_of(_doc(world), "T") and tuple(toks) == s1.sent_labels[sid]
    assert len(seq) == len(clip.seq)                                    # the whole clip (no cut)
    # S1 draws its written sentences from the same lists as S0 (stage D)
    assert s1.sentences == s0.sentences and len(s0.sentences) == 20


# ------------------------------------------------------------------ --init
def test_init_keeps_all_weights(world, tmp_path):
    torch = pytest.importorskip("torch")
    from rumooz_ml.psl_sent.model import SignCTC
    tokens = json.loads(Path(world["d_vocab"]).read_text(encoding="utf-8"))["tokens"]
    torch.manual_seed(7)
    m = SignCTC(len(tokens), d_model=32, n_layers=2, n_heads=2, ff=64)
    for p in m.parameters():
        p.data.normal_()
    kw = {"n_signs": len(tokens), "d_model": 32, "n_layers": 2, "n_heads": 2, "ff": 64}
    torch.save({"state_dict": m.state_dict(), "tokens": tokens, "settings": {"name": "tiny"}, "model_kwargs": kw},
               tmp_path / "model.pt")
    got, info = STR.load_init(tmp_path / "model.pt", tokens)
    a, b = m.state_dict(), got.state_dict()
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    assert info["tensors"] == len(a) and info["model_kwargs"] == kw
    with pytest.raises(STR.RefusedError):
        STR.load_init(tmp_path / "model.pt", tokens[:-1])
    with pytest.raises(STR.RefusedError):
        STR.load_init(tmp_path / "model.pt", list(reversed(tokens)))


# ------------------------------------------------------------------ tiny end-to-end runs (torch, CPU)
def _args(w, out, arm, init, steps=3):
    return ["--arm", arm, "--seed", "0", "--steps", str(steps), "--batch", "4", "--max-len", "400", "--workers", "0",
            "--device", "cpu", "--threads", "2", "--init", str(init), "--points", str(w["pack"]), "--extra",
            str(w["extra"]), "--vocab", str(w["vocab"]), "--d-vocab", str(w["d_vocab"]), "--words", str(w["words"]),
            "--signers", str(w["signers"]), "--folds-dir", str(w["folds"]), "--pool-dir", str(w["tmp"] / "pools"),
            "--d-pool-dir", str(w["tmp"] / "d_pools"), "--split", str(w["split"]), "--gloss", str(w["gloss"]),
            "--twins", str(w["twins"]), "--out", str(out), "--log-every", "1", "--n-sentences", "5",
            "--pieces", str(w["pieces"]), "--diag-examples", "300"]


def test_tiny_s_runs_scorer_eval_and_grid(world, tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)
    from rumooz_ml.psl_sent.model import SignCTC
    tokens = json.loads(Path(world["d_vocab"]).read_text(encoding="utf-8"))["tokens"]
    kw = {"n_signs": len(tokens), "d_model": 32, "n_layers": 2, "n_heads": 2, "ff": 64}
    torch.manual_seed(1)
    init = tmp_path / "init" / "model.pt"
    init.parent.mkdir()
    torch.save({"state_dict": SignCTC(**kw).state_dict(), "tokens": tokens, "settings": {"name": "tiny"},
                "model_kwargs": kw}, init)
    doc = _doc(world)
    n_other = len(keys_of(doc, "other"))
    runs = tmp_path / "runs"
    for arm in ("S0", "S1"):
        d = runs / f"{arm}_ALL_seed0_t"
        assert STR.main(_args(world, d, arm, init)) == 0
        st = json.loads((d / "settings.json").read_text(encoding="utf-8"))
        assert st["stage"] == "S" and st["arm"] == arm and st["n_sentences_total"] == 20
        assert abs(st["lr"] - 1e-4) < 1e-12 and st["init"]["sha256"] and st["smoke_model"]
        dp = st["decoded_per_test"]
        assert dp["test10"] == len(keys_of(doc, "U")) and dp["test11"] == len(keys_of(doc, "X"))
        assert dp["test3"] == n_other and st["test3_rows_dropped_in_T_U_X"] == 2 * 22
        dk = st["data"]["diagnostics_first_examples"]["kinds"]
        assert (any(k.startswith(SENT_REAL) for k in dk)) == (arm == "S1")
        rows = [json.loads(x) for x in (d / "decoded.jsonl").read_text(encoding="utf-8").splitlines()]
        t10 = [r for r in rows if r["test"] == "test10"]
        assert all(set(r) >= {"test", "id", "sentence", "group", "ref", "hyp", "n_frames"} for r in t10)
        assert {r["id"] for r in rows if r["test"] == "test3"} == keys_of(doc, "other")
        lr = [float(x.split(",")[2]) for x in (d / "loss_curve.csv").read_text(encoding="utf-8").splitlines()[1:]]
        assert max(lr) <= 1e-4 + 1e-12
    # a split file that is not the rule's output is refused
    bad = _doc(world)
    bad["sentences"][0]["group"] = "T" if bad["sentences"][0]["group"] != "T" else "U"
    (tmp_path / "bad_split.json").write_text(json.dumps(bad), encoding="utf-8")
    a = _args(world, runs / "bad", "S1", init)
    a[a.index("--split") + 1] = str(tmp_path / "bad_split.json")
    assert STR.main(a) == 2 and not (runs / "bad").exists()
    # an init model with another sign list is refused
    torch.save({"state_dict": SignCTC(**dict(kw, n_signs=len(tokens) - 1)).state_dict(), "tokens": tokens[:-1],
                "settings": {}, "model_kwargs": dict(kw, n_signs=len(tokens) - 1)}, tmp_path / "other.pt")
    assert STR.main(_args(world, runs / "bad", "S0", tmp_path / "other.pt")) == 2 and not (runs / "bad").exists()
    # the saved-model evaluation and the scorer
    ev = _load(ROOT / "scripts/psl_sent/s_eval_saved.py", "s_eval_saved_for_tests")
    summ = tmp_path / "base.json"
    assert ev.main(["--model", str(runs / "S1_ALL_seed0_t"), "--points", str(world["pack"]), "--split",
                    str(world["split"]), "--summary", str(summ)]) == 0
    base = json.loads(summ.read_text(encoding="utf-8"))
    assert base["test10"]["clips"] == len(keys_of(doc, "U")) and base["test11"]["clips"] == len(keys_of(doc, "X"))
    rows = [json.loads(x) for x in (runs / "S1_ALL_seed0_t" / "decoded.jsonl").read_text(encoding="utf-8").splitlines()]
    sc = _load(ROOT / "scripts/psl_sent/s_score_runs.py", "s_score_runs_for_tests")
    assert sc.score_s_tests(rows)["test10"] == base["test10"]          # same answers as the run's own decoding
    assert sc.main(["--runs", str(runs), "--out", str(tmp_path / "score")]) == 2          # smoke refused
    assert sc.main(["--runs", str(runs), "--out", str(tmp_path / "score"), "--allow-smoke", "--baseline",
                    str(summ)]) == 0
    res = json.loads((tmp_path / "score" / "results.json").read_text(encoding="utf-8"))
    assert set(res["runs"]) == {"S0_ALL_seed0_t", "S1_ALL_seed0_t"} and res["reading_S4"]["applied"]
    r = res["runs"]["S1_ALL_seed0_t"]
    assert r["test10"]["clips"] == len(keys_of(doc, "U")) and r["test7"]["all"]["clips"] == 96
    assert set(r["limits"]) >= {"test2_exact", "test5_right", "test6_wer", "test7_all", "all_kept"}
    # the grid: parsing, slots, one run through the queue (in this process)
    g = _load(ROOT / "scripts/psl_sent/s_run_grid.py", "s_run_grid_for_tests")
    assert g.parse_item("S1:ALL:0:27658:2N") == ("S1", "ALL", 0, 27658, "2N")
    for s in ("D1:ALL:0:5:x", "S1:R1:0:5:x", "S1:ALL:0:5"):
        with pytest.raises(ValueError):
            g.parse_item(s)
    items = [g.parse_item(s) for s in ("S0:ALL:0:2:2N", "S1:ALL:0:2:2N")]
    q = g.slot_queues(items, [0, 1])
    assert list(q[0]) == items[:1] and list(q[1]) == items[1:]
    calls = []

    class Done:
        def __init__(self, rc):
            self.returncode = rc

    def fake_run(cmd, env=None, stdout=None, stderr=None):
        args = cmd[cmd.index(str(g.HERE / "s_train_run.py")) + 1:]
        calls.append(args[args.index("--out") + 1])
        return Done(STR.main(args + ["--threads", "2", "--diag-examples", "10"]))
    g.subprocess.run = fake_run
    common = ["--init", str(init), "--points", str(world["pack"]), "--extra", str(world["extra"]),
              "--vocab", str(world["vocab"]), "--d-vocab", str(world["d_vocab"]), "--words", str(world["words"]),
              "--signers", str(world["signers"]), "--split", str(world["split"]), "--gloss", str(world["gloss"]),
              "--twins", str(world["twins"]), "--folds-dir", str(world["folds"]), "--pool-dir",
              str(world["tmp"] / "pools"), "--d-pool-dir", str(world["tmp"] / "d_pools"), "--n-sentences", "5",
              "--pieces", str(world["pieces"]), "--gpus", "0", "--workers-per-run", "0", "--batch", "4",
              "--max-len", "400", "--out", str(tmp_path / "grid")]
    assert g.main(["S1:ALL:0:2:2N"] + common) == 0
    assert [Path(c).name for c in calls] == ["S1_ALL_seed0_2N"]
    assert g.main(["S1:ALL:0:2:2N"] + common) == 0 and len(calls) == 1          # resumable
