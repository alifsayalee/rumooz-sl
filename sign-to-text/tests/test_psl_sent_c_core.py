"""Stage C (PSL_SENTENCE_PLAN.md, Addendum 12): arm C1 (real word pieces), set ALL, test 6, and the stage-C scripts,
on the synthetic stage-B world of tests/test_psl_sent_b_core.py plus a synthetic pieces file. The last tests run
tiny CPU trainings (smoke model, a few steps)."""
from __future__ import annotations

import argparse
import csv
import hashlib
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


CORE = _load(ROOT / "tests/test_psl_sent_b_core.py", "b_core_for_c_tests")

from rumooz_ml.psl_sent.b_compose import BComposer  # noqa: E402
from rumooz_ml.psl_sent.b_data import (BanRuns, BGuard, ForbiddenClipError, banned_runs, forbidden_for_run,  # noqa: E402
                                       make_ban, pack_columns, read_cslr, read_folds)
from rumooz_ml.psl_sent.c_compose import (C_SHARES, CComposer, Piece, build_test6, check_piece_rows,  # noqa: E402
                                          ok_pieces, prepared_lengths, read_piece_rows, sets_with_all,
                                          run_test2_keys)
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402

CS = read_cslr(ROOT)
LABELS = {n: tuple(s.tokens) for n, s in CS.items()}
BAD_CLIP = "cslr/S201"            # all its rows ok == 0 in the synthetic pieces file


def write_pieces(path: Path, pack: Path, bad_clip: str = BAD_CLIP):
    """Every synthetic CSLR clip cut into equal pieces, one per label word (ok = 1), except bad_clip (ok = 0)."""
    lengths = prepared_lengths(pack)
    cols = pack_columns(pack)
    fields = ["clip_id", "sentence", "pos", "n_tokens", "lemma", "start", "end", "n_frames", "dtw_cost", "mirrored",
              "is_reference", "unsure", "ok"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k, s, g in zip(cols["key"], cols["source"], cols["group"]):
            k, s, g = str(k), str(s), str(g)
            if s != "cslr":
                continue
            no = int(g.split(":")[1])
            lab, n = LABELS[no], lengths[k]
            bounds = np.linspace(0, n, len(lab) + 1).astype(int)
            for j, t in enumerate(lab):
                ok = k != bad_clip
                w.writerow({"clip_id": k, "sentence": no, "pos": j, "n_tokens": len(lab), "lemma": t,
                            "start": int(bounds[j]) if ok else 5, "end": int(bounds[j + 1]) - 1 if ok else 4,
                            "n_frames": n, "dtw_cost": 1.0, "mirrored": 0, "is_reference": 0, "unsure": 0,
                            "ok": int(ok)})


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cworld")
    pack, vocab, folds = CORE.synth_world(tmp)
    write_pieces(tmp / "pieces.csv", pack)
    return {"pack": pack, "vocab": vocab, "folds": folds, "tmp": tmp, "pieces": tmp / "pieces.csv"}


def _ns(w, max_len=600):
    return argparse.Namespace(points=str(w["pack"]), vocab=str(w["vocab"]), folds_dir=str(w["folds"]), max_len=max_len,
                              pool_dir=str(w["tmp"] / "pools"), n_sentences=50, pieces=str(w["pieces"]))


def _ccomp(w, rset="R1", seed=0, pieces=None, extra_real=None):
    """A C1 composer built by hand (as c_train_run.build does), from the guarded pack."""
    from rumooz_ml.psl_sent.tight import tight_cut_raw
    sets, t2, t5 = read_folds(w["folds"])
    sets = sets_with_all(sets, LABELS)
    cols = pack_columns(w["pack"])
    why = forbidden_for_run(cols, "B1", rset, sets, t2, t5)
    pk = PointsPack(w["pack"], guard=BGuard(why, why))
    tokens = json.loads(w["vocab"].read_text(encoding="utf-8"))["tokens"]
    clips, tight, real = {}, {}, {}
    train = set(sets["sets"][rset]["training"])
    for k, s, lem, g in zip(cols["key"], cols["source"], cols["lemma"], cols["group"]):
        k, s, lem, g = str(k), str(s), str(lem), str(g)
        if k in why:
            continue
        if s in ("dict", "hfad"):
            raw = pk.raw(k)
            c = prepare(raw)
            tc = tight_cut_raw(raw)
            tight[k] = None if tc.fallback else (tc.start, tc.end)
            clips.setdefault(lem, []).append(c)
        elif s == "cslr" and int(g.split(":")[1]) in train:
            real.setdefault(int(g.split(":")[1]), []).append(prepare(pk.raw(k)))
    for no, c in (extra_real or []):
        real.setdefault(no, []).append(c)
    keys = {c.key for v in real.values() for c in v}
    ok = ok_pieces(read_piece_rows(w["pieces"]))
    if pieces is None:
        pieces = [p for p in ok if p.clip_id in keys]
    return CComposer(clips, tight, CORE.POOL, make_ban(ROOT), tokens, 600, seed, real_clips=real,
                     real_labels=LABELS, pieces=pieces, forbidden_keys=why), why, sets, t2


# ------------------------------------------------------------------ the mix, the labels, the leak rules
def test_c1_mix_shares_and_labels(world):
    comp, why, sets, t2 = _ccomp(world)
    held = {LABELS[n] for n in (7, 8, 12)}
    train_labels = {LABELS[n] for n in sets["sets"]["R1"]["training"]}
    n, kinds = 1200, []
    for i in range(n):
        f, toks, kind = comp.example(i)
        kinds.append(kind)
        t = tuple(toks)
        assert t not in held and comp.held_ban.find(t) is None
        if kind == "piece_seq":
            assert t not in train_labels and len(set(t)) == len(t) and 1 <= len(t) <= 6
            assert all(x in comp.pieces for x in t)
        elif kind == "piece_mix":
            assert t in {tuple(s) for s in CORE.POOL} and any(x in comp.pieces for x in t)
    share = lambda ks: sum(kinds.count(k) for k in ks) / n  # noqa: E731
    assert abs(share(("real", "real_pair", "real_plus")) - C_SHARES[0]) < 0.04
    assert abs(share(("piece_seq",)) - C_SHARES[1]) < 0.04
    assert abs(share(("piece_mix",)) - C_SHARES[2]) < 0.04
    assert abs(share(("written", "single", "random")) - C_SHARES[3]) < 0.04
    assert 0.52 < kinds.count("written") / max(1, share(("written", "single", "random")) * n) < 0.68
    # many draws of piece-sentence words: never a training label, never a held-out run
    rng = np.random.default_rng(5)
    for _ in range(3000):
        ws = tuple(comp._piece_words_draw(rng))
        assert ws not in train_labels and comp.held_ban.find(ws) is None


def test_pieces_only_from_training_clips(world):
    comp, why, sets, t2 = _ccomp(world)
    t2keys = {k for ids in t2["clips"].values() for k in ids}
    used = {p.clip_id for ps in comp.pieces.values() for p in ps}
    assert used and not used & set(why) and not used & t2keys
    assert all(int(k[len("cslr/S"):-2]) in sets["sets"]["R1"]["training"] for k in used)
    assert BAD_CLIP not in used                                        # ok == 0 rows are never used
    assert not {"tv", "see", "english", "speak", "know", "hungry"} & set(comp.pieces)   # R1's new words
    ok = ok_pieces(read_piece_rows(world["pieces"]))
    train_keys = {c.key for v in comp.real.values() for c in v}
    good = [p for p in ok if p.clip_id in train_keys]
    held_piece = next(p for p in ok if p.sentence == 7)
    t2_piece = next(p for p in ok if p.clip_id in t2keys and p.sentence == 1)
    for sneak in (held_piece, t2_piece):
        with pytest.raises(ForbiddenClipError):
            _ccomp(world, pieces=good + [sneak])
    # a test-2 clip smuggled in as a real training clip (with its pieces) is caught by the forbidden list
    pk = PointsPack(world["pack"])
    with pytest.raises(ForbiddenClipError):
        _ccomp(world, extra_real=[(1, prepare(pk.raw(t2_piece.clip_id)))])
    # a piece that claims another sentence than its clip's
    p = good[0]
    with pytest.raises(ForbiddenClipError):
        _ccomp(world, pieces=good + [Piece(p.clip_id, p.sentence + 1, p.pos, p.lemma, p.start, p.end)])


def test_piece_frames_follow_the_label(world):
    """Marking trick of test_real_examples_frames_follow_the_label: every piece and every dictionary clip gets its
    own mark in one body point (x = k, y = k * k); the marks read from the frames (before the whole-example
    augmentation, which these helpers do not apply) must spell the label, for piece_seq and piece_mix."""
    comp, *_ = _ccomp(world)
    ident, k = {}, 0
    for key in sorted(comp.piece_clips):
        no, c = comp.piece_clips[key]
        c.seq.found[:, 0] = True
    for w in comp.piece_words:
        for p in comp.pieces[w]:
            k += 1
            seq = comp.piece_clips[p.clip_id][1].seq
            seq.xy[p.start:p.end + 1, 0, 0], seq.xy[p.start:p.end + 1, 0, 1] = float(k), float(k * k)
            ident[k] = (p.lemma,)
    for lem in sorted(comp.clips):
        for c in comp.clips[lem]:
            k += 1
            c.seq.xy[:, 0, 0], c.seq.xy[:, 0, 1] = float(k), float(k * k)
            c.seq.found[:, 0] = True
            ident[k] = (lem,)
    n_piece_marks = sum(len(v) for v in comp.pieces.values())         # marks 1..n_piece_marks are pieces
    n_piece_in_mix = 0
    for fn in (comp._piece_seq_example, comp._piece_mix_example):
        for i in range(300):
            seq, toks = fn(np.random.default_rng([9, 0, i]))
            x, y = seq.xy[:, 0, 0], seq.xy[:, 0, 1]
            ids = [int(round(float(a))) for a, b_ in zip(x, y)
                   if abs(a - round(float(a))) < 1e-3 and abs(b_ - a * a) < 1e-2 and round(float(a)) >= 1]
            order = [a for j, a in enumerate(ids) if j == 0 or a != ids[j - 1]]
            assert sum((ident[a] for a in order), ()) == tuple(toks), (fn.__name__, order, toks)
            if fn == comp._piece_mix_example:
                n_piece_in_mix += sum(1 for a in order if a <= n_piece_marks)
            else:
                assert all(a <= n_piece_marks for a in order)          # a piece sentence is pieces only
    assert n_piece_in_mix > 0                                           # mixed sentences do use real pieces


def test_determinism_and_b_arms_unchanged(world):
    comp, *_ = _ccomp(world, seed=4)
    comp2, *_ = _ccomp(world, seed=4)
    for i in (0, 3, 17, 99, 250):
        f1, t1, k1 = comp.example(i)
        f2, t2_, k2 = comp2.example(i)
        assert t1 == t2_ and k1 == k2 and np.array_equal(f1, f2)
    # b_compose.py is the file that made the stage-B results (plan Addendum 10): not touched by stage C
    h = hashlib.sha256((ROOT / "rumooz_ml/psl_sent/b_compose.py").read_bytes()).hexdigest()
    assert h == "e7c8248ac4282aa791202016cabba2851d3e9f25879e177888313347d0e37887"
    # B0 / B1 built by the stage-C training script make the same examples as built by the stage-B script
    btr = _load(ROOT / "scripts/psl_sent/b_train_run.py", "b_train_run_for_c_tests")
    ctr = _load(ROOT / "scripts/psl_sent/c_train_run.py", "c_train_run_for_c_tests")
    for arm, rset in (("B1", "R1"), ("B0", None)):
        cb, _, _ = btr.build(_ns(world), arm, rset, 0)
        cc, _, _ = ctr.build(_ns(world), arm, rset, 0)
        assert type(cc) is BComposer
        for i in range(25):
            fa, ta, ka = cb.example(i)
            fb, tb, kb = cc.example(i)
            assert ta == tb and ka == kb and np.array_equal(fa, fb)


def test_set_all(world):
    sets, t2, t5 = read_folds(world["folds"])
    sx = sets_with_all(sets, LABELS)
    assert "ALL" not in sets["sets"] and sx["sets"]["ALL"]["held_out"] == []
    assert sx["sets"]["ALL"]["training"] == sorted(LABELS) and len(LABELS) == 14
    cols = pack_columns(world["pack"])
    why = forbidden_for_run(cols, "B1", "ALL", sx, t2, t5)
    keys = [str(k) for k in cols["key"]]
    t2keys = {k for ids in t2["clips"].values() for k in ids}
    assert all(k in why for k in t2keys)
    assert len([k for k in keys if k.startswith("cslr/") and k not in why]) == 14 * 4
    comp, *_ = _ccomp(world, rset="ALL")
    assert len(comp.real) == 14 and not comp.held_ban.runs
    words = {t for lab in LABELS.values() for t in lab}
    assert set(comp.piece_words) == words                      # every label word has training pieces
    assert run_test2_keys(sx, t2, "ALL") == t2keys and run_test2_keys(sx, t2, None) == t2keys
    assert run_test2_keys(sx, t2, "R1") == {k for no, ids in t2["clips"].items() if int(no) not in (7, 8, 12)
                                               for k in ids}


def test_test6_construction(world):
    ctr = _load(ROOT / "scripts/psl_sent/c_train_run.py", "c_train_run_for_t6")
    sets, t2, t5 = read_folds(world["folds"])
    sx = sets_with_all(sets, LABELS)
    a = ctr.test6_items(str(world["pack"]), str(world["pieces"]), sx, t2, "R1")
    b = ctr.test6_items(str(world["pack"]), str(world["pieces"]), sx, t2, "R1")
    assert len(a) == 300
    t2r1 = run_test2_keys(sx, t2, "R1")
    ban = BanRuns(banned_runs(CS))
    for x, y in zip(a, b):
        assert x["id"] == y["id"] and x["ref"] == y["ref"] and np.array_equal(x["seq"].xy, y["seq"].xy)
        assert 2 <= len(x["ref"]) <= 5 and len(set(x["ref"])) == len(x["ref"])
        assert ban.find(x["ref"]) is None
        clips = [pid.split("@")[0] for pid in x["pieces"]]
        assert set(clips) <= t2r1 and BAD_CLIP not in clips
        assert x["id"].split(":", 1)[1] == "+".join(x["pieces"])
    assert not {"tv", "see", "english", "speak", "know", "hungry"} & {t for x in a for t in x["ref"]}
    # set ALL: pieces of every test-2 clip, so also the words of sentences 7, 8 and 12
    c = ctr.test6_items(str(world["pack"]), str(world["pieces"]), sx, t2, "ALL")
    assert len(c) == 300 and {"tv", "hungry"} & {t for x in c for t in x["ref"]}
    # a draw holding a banned run is skipped: with every word but one banned alone, nothing survives
    ok = [p for p in ok_pieces(read_piece_rows(world["pieces"])) if p.clip_id in t2r1]
    words = sorted({p.lemma for p in ok})
    tight_ban = BanRuns({(w,) for w in words[1:]})                 # only the first word is allowed alone
    assert build_test6(ok, {}, tight_ban, n=5) == []               # nothing of 2+ words survives the ban


def test_piece_file_checks(world):
    rows = read_piece_rows(world["pieces"])
    lengths = prepared_lengths(world["pack"])
    cols = pack_columns(world["pack"])
    groups = {str(k): str(g) for k, g in zip(cols["key"], cols["group"])}
    assert check_piece_rows(rows, lengths, groups, LABELS) == []
    pk = PointsPack(world["pack"])
    assert all(len(prepare(pk.raw(k)).seq) == n for k, n in list(lengths.items())[:40])   # = prepared length
    out = [dict(r) for r in rows]
    i = next(j for j, r in enumerate(out) if r["ok"] == "1")
    out[i]["end"] = str(int(out[i]["n_frames"]) + 3)
    assert "outside the clip" in check_piece_rows(out, lengths, groups, LABELS)[0]
    out = [dict(r) for r in rows] + [dict(rows[0], clip_id="cslr/S999")]
    assert "not in the pack" in check_piece_rows(out, lengths, groups, LABELS)[0]
    out = [dict(rows[0], lemma="mother")]
    assert "label of sentence" in check_piece_rows(out, lengths, groups, LABELS)[0]


# ------------------------------------------------------------------ tiny end-to-end runs (torch, CPU)
def _args(w, out, arm, rset, steps=3, pieces=None):
    a = ["--arm", arm, "--seed", "0", "--steps", str(steps), "--batch", "4", "--max-len", "400", "--workers", "0",
         "--device", "cpu", "--threads", "2", "--smoke-model", "--points", str(w["pack"]), "--vocab", str(w["vocab"]),
         "--folds-dir", str(w["folds"]), "--pool-dir", str(w["tmp"] / "pools"), "--out", str(out),
         "--log-every", "1", "--n-sentences", "50", "--pieces", str(pieces or w["pieces"])]
    return a + (["--set", rset] if rset else [])


def test_tiny_c1_runs_test6_scorer_and_eval(world, capsys):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)
    ctr = _load(ROOT / "scripts/psl_sent/c_train_run.py", "c_train_run_for_e2e")
    runs = world["tmp"] / "runs"
    assert ctr.main(_args(world, runs / "C1_R1_seed0", "C1", "R1")) == 0
    assert ctr.main(_args(world, runs / "C1_ALL_seed0", "C1", "ALL")) == 0
    for name, want in (("C1_R1_seed0", {"test1": 15, "test2": 11, "test3": 4, "test4": 2, "test5": 5, "test6": 300}),
                       ("C1_ALL_seed0", {"test2": 14, "test3": 4, "test4": 2, "test5": 5, "test6": 300})):
        d = runs / name
        rows = [json.loads(x) for x in (d / "decoded.jsonl").read_text(encoding="utf-8").splitlines()]
        got = {}
        for r in rows:
            got[r["test"]] = got.get(r["test"], 0) + 1
        assert got == want, (name, got)
        t6 = [r for r in rows if r["test"] == "test6"]
        assert all(r["id"].startswith("test6/") and 2 <= len(r["ref"]) <= 5 for r in t6)
        st = json.loads((d / "settings.json").read_text(encoding="utf-8"))
        assert st["arm"] == "C1" and st["data"]["pieces"]["per_word"] and len(st["data"]["pieces"]["sha256"]) == 64
        inp = json.loads((d / "inputs.json").read_text(encoding="utf-8"))
        assert inp["pieces"]["sha256"] == st["data"]["pieces"]["sha256"]
    st_all = json.loads((runs / "C1_ALL_seed0" / "settings.json").read_text(encoding="utf-8"))
    assert len(st_all["data"]["real_training_clips"]) == 14
    assert all(v == 4 for v in st_all["data"]["real_training_clips"].values())
    # refusals: a piece outside its clip, a clip that is not in the pack
    rows = read_piece_rows(world["pieces"])
    bad = world["tmp"] / "bad_pieces.csv"
    for change in ({"end": "999"}, {"clip_id": "cslr/S999"}):
        with open(bad, "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows([dict(rows[0], **change)] + rows[1:])
        assert ctr.main(_args(world, runs / "C1_bad", "C1", "R1", pieces=bad)) == 2
        assert not (runs / "C1_bad").exists()
    with pytest.raises(SystemExit):                                   # C1 needs a set
        ctr.main(_args(world, runs / "x", "C1", None))
    # the scorer
    sc = _load(ROOT / "scripts/psl_sent/c_score_runs.py", "c_score_runs_for_tests")
    assert sc.main(["--runs", str(runs), "--out", str(world["tmp"] / "score")]) == 2       # smoke runs refused
    assert sc.main(["--runs", str(runs), "--out", str(world["tmp"] / "score"), "--allow-smoke"]) == 0
    res = json.loads((world["tmp"] / "score" / "results.json").read_text(encoding="utf-8"))
    assert set(res["runs"]) == {"C1_R1_seed0", "C1_ALL_seed0"}
    assert res["runs"]["C1_R1_seed0"]["test6"]["sequences"] == 300
    assert set(res["runs"]["C1_R1_seed0"]["test1"]["sentences"]) == {"7", "8", "12"}
    assert res["runs"]["C1_ALL_seed0"]["test1"] is None
    assert (world["tmp"] / "score" / "RESULTS.md").exists()
    # saved models on test 6
    ev = _load(ROOT / "scripts/psl_sent/c_eval_saved.py", "c_eval_saved_for_tests")
    capsys.readouterr()
    assert ev.main(["--runs", str(runs), "--models", "C1_R1_seed0,C1_ALL_seed0", "--points", str(world["pack"]),
                    "--folds-dir", str(world["folds"]), "--pieces", str(world["pieces"])]) == 0
    out = capsys.readouterr().out
    assert "C1_R1_seed0" in out and "C1_ALL_seed0" in out and "test 6" in out
    # the same rows as the run's own decoding
    rows = [json.loads(x) for x in (runs / "C1_R1_seed0" / "decoded.jsonl").read_text(encoding="utf-8").splitlines()]
    t6 = {r["id"]: r["hyp"] for r in rows if r["test"] == "test6"}
    res_ev = ev.evaluate(runs / "C1_R1_seed0", None, str(world["pack"]), str(world["folds"]), str(world["pieces"]))
    assert {r["id"]: r["hyp"] for r in res_ev["rows"]} == t6


def test_grid_queue_on_cpu(world, monkeypatch):
    """c_run_grid.py with --gpus 0: runs in the given order on one CPU slot, resumable (the training script is
    called in this process instead of a subprocess, to keep to one Python process)."""
    pytest.importorskip("torch")
    g = _load(ROOT / "scripts/psl_sent/c_run_grid.py", "c_run_grid_for_tests")
    assert g.parse_item("C1:ALL:0:27658") == ("C1", "ALL", 0, 27658)
    assert g.parse_item("B0:-:1:5") == ("B0", None, 1, 5)
    with pytest.raises(ValueError):
        g.parse_item("C1:R9:0:5")
    with pytest.raises(ValueError):
        g.parse_item("C1:-:0:5")
    assert g.run_name("C1", "R1", 0) == "C1_R1_seed0" and g.run_name("B0", None, 1) == "B0_seed1"
    ctr = _load(ROOT / "scripts/psl_sent/c_train_run.py", "c_train_run_for_grid")
    calls = []

    class Done:
        def __init__(self, rc):
            self.returncode = rc

    def fake_run(cmd, env=None, stdout=None, stderr=None):
        args = cmd[cmd.index(str(g.HERE / "c_train_run.py")) + 1:]
        calls.append(args[args.index("--out") + 1])
        return Done(ctr.main(args + ["--threads", "2"]))
    monkeypatch.setattr(g.subprocess, "run", fake_run)
    out = world["tmp"] / "grid"
    common = ["--points", str(world["pack"]), "--vocab", str(world["vocab"]), "--folds-dir", str(world["folds"]),
              "--pool-dir", str(world["tmp"] / "pools"), "--n-sentences", "50", "--pieces", str(world["pieces"]),
              "--gpus", "0", "--workers-per-run", "0", "--batch", "4", "--max-len", "400", "--smoke-model",
              "--out", str(out)]
    assert g.main(["C1:R2:0:2", "B1:ALL:0:2"] + common) == 0
    assert [Path(c).name for c in calls] == ["C1_R2_seed0", "B1_ALL_seed0"]
    st = json.loads((out / "grid_status.json").read_text(encoding="utf-8"))
    assert st["C1_R2_seed0"]["state"] == "done" and st["B1_ALL_seed0"]["state"] == "done"
    assert g.main(["C1:R2:0:2", "B1:ALL:0:2"] + common) == 0          # resumable: both skipped
    assert len(calls) == 2
