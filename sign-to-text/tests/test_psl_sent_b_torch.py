"""Stage B, torch part: a TINY end-to-end run of B0 and B1 (smoke model, synthetic pack, a few CPU steps) through
b_train_run.py and b_score_runs.py; the model file is written and loads; timing mode needs no test list.
The sentence writer is replaced by a fixed pool here (the real writer is exercised by b_make_test_lists)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CORE = _load(ROOT / "tests/test_psl_sent_b_core.py", "b_core_for_torch_tests")


@pytest.fixture
def world(tmp_path):
    pack, vocab, folds = CORE.synth_world(tmp_path)          # also writes pool files (fixed sentences) to tmp/pools
    tr = _load(ROOT / "scripts/psl_sent/b_train_run.py", "b_train_run_for_tests")
    return tr, pack, vocab, folds, tmp_path


def _args(pack, vocab, folds, out, arm, rset=None, seed=0, workers=0):
    a = ["--arm", arm, "--seed", str(seed), "--steps", "3", "--batch", "4", "--max-len", "400", "--workers", str(workers),
         "--device", "cpu", "--threads", "2", "--smoke-model", "--points", str(pack), "--vocab", str(vocab),
         "--folds-dir", str(folds), "--pool-dir", str(Path(folds).parent / "pools"), "--out", str(out),
         "--log-every", "1", "--n-sentences", "50"]
    return a + (["--set", rset] if rset else [])


def test_tiny_b0_b1_runs_model_file_and_scorer(world):
    tr, pack, vocab, folds, tmp = world
    runs = tmp / "runs"
    assert tr.main(_args(pack, vocab, folds, runs / "B0_seed0", "B0")) == 0
    assert tr.main(_args(pack, vocab, folds, runs / "B1_R1_seed0", "B1", "R1")) == 0
    for name, want in (("B0_seed0", {"cslr": 70, "test3": 4, "test4": 2, "test5": 5}),
                       ("B1_R1_seed0", {"test1": 15, "test2": 11, "test3": 4, "test4": 2, "test5": 5})):
        d = runs / name
        assert {"decoded.jsonl", "model.pt", "settings.json", "inputs.json", "loss_curve.csv", "done.json"} <= \
            {p.name for p in d.iterdir()}
        rows = [json.loads(x) for x in (d / "decoded.jsonl").read_text(encoding="utf-8").splitlines()]
        got = {}
        for r in rows:
            got[r["test"]] = got.get(r["test"], 0) + 1
        assert got == want, (name, got)
        st = json.loads((d / "settings.json").read_text(encoding="utf-8"))
        assert st["data"]["forbidden_clips"] > 0
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=True)
        from rumooz_ml.psl_sent.model import SignCTC
        m = SignCTC(**ck["model_kwargs"])
        m.load_state_dict(ck["state_dict"])
        assert ck["tokens"] == json.loads(vocab.read_text(encoding="utf-8"))["tokens"]
        assert m.ctc_head.out_features == len(ck["tokens"]) + 1               # the vocabulary plus the CTC blank
    st1 = json.loads((runs / "B1_R1_seed0" / "settings.json").read_text(encoding="utf-8"))
    assert set(st1["data"]["real_training_clips"]) == {str(n) for n in (1, 2, 3, 4, 5, 6, 9, 10, 13, 14, 15)}
    assert all(v == 4 for v in st1["data"]["real_training_clips"].values())      # 5 clips minus 1 test-2 clip
    inp = json.loads((runs / "B1_R1_seed0" / "inputs.json").read_text(encoding="utf-8"))
    assert inp["sentence_pool"]["file"] == "b_pool_seed0.json.gz" and len(inp["sentence_pool"]["sha256"]) == 64
    sr = _load(ROOT / "scripts/psl_sent/b_score_runs.py", "b_score_runs_for_tests")
    twins = tmp / "twins.csv"                                                   # written by b_make_test_lists
    assert sr.main(["--runs", str(runs), "--twins", str(twins)]) == 2             # smoke-model runs refused
    assert sr.main(["--runs", str(runs), "--twins", str(twins), "--allow-smoke"]) == 0
    res = json.loads((runs / "results.json").read_text(encoding="utf-8"))
    assert set(res["test1"]["R1"]["runs"]) == {"B0_seed0", "B1_R1_seed0"}
    assert res["test1"]["R1"]["reference_lines"]["silent"]["content_wer"] == 1.0
    assert res["rule_R1"]["available"] is False
    assert "B1_R1_seed0" in res["test5"]


def test_model_is_saved_before_decoding(world, monkeypatch):
    tr, pack, vocab, folds, tmp = world
    out = tmp / "runs" / "B1_R1_seed0"

    def boom(*a, **k):
        assert (out / "model.pt").exists()                                       # saved before decoding starts
        raise RuntimeError("decoding failed")
    monkeypatch.setattr(tr, "decode", boom)
    assert tr.main(_args(pack, vocab, folds, out, "B1", "R1")) == 3
    assert (out / "model.pt").exists() and not (out / "done.json").exists()


def test_run_start_refusals_exit_2(world):
    tr, pack, vocab, folds, tmp = world
    v = json.loads(vocab.read_text(encoding="utf-8"))
    out = tmp / "runs" / "B0_seed0"
    vocab.write_text(json.dumps(dict(v, freeze_gate={"passed": False})), encoding="utf-8")
    assert tr.main(_args(pack, vocab, folds, out, "B0")) == 2                       # freeze gate, every arm
    vocab.write_text(json.dumps(v), encoding="utf-8")
    # the pool was made for the old vocabulary file: after any change of the vocabulary it is refused
    vocab.write_text(json.dumps(dict(v, note="changed")), encoding="utf-8")
    assert tr.main(_args(pack, vocab, folds, out, "B0")) == 2
    vocab.write_text(json.dumps(v), encoding="utf-8")
    CORE.write_pools(tmp / "pools", vocab, pack)
    s = json.loads((folds / "b_sets.json").read_text(encoding="utf-8"))
    (folds / "b_sets.json").write_text(json.dumps(dict(s, pack_sha256="0" * 64)), encoding="utf-8")
    assert tr.main(_args(pack, vocab, folds, out, "B0")) == 2                       # lists made from another pack
    (folds / "b_sets.json").write_text(json.dumps(s), encoding="utf-8")
    assert tr.main(_args(pack, vocab, folds, out, "B0") + ["--amp"]) == 2           # AMP refused unless forced
    out.mkdir(parents=True, exist_ok=True)
    (out / "notes.txt").write_text("x", encoding="utf-8")
    assert tr.main(_args(pack, vocab, folds, out, "B0")) == 2                       # will not clear a foreign folder


@pytest.mark.skipif(not __import__("os").environ.get("RUMOOZ_B_WORKERS_TEST"),
                    reason="set RUMOOZ_B_WORKERS_TEST=1 to run (two loader worker processes need memory)")
def test_loader_workers_give_the_same_batches(world):
    _, pack, vocab, folds, tmp = world
    import argparse
    sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))
    import b_train_run as tr          # by its real name: Windows loader workers re-import the dataset class
    a = argparse.Namespace(points=str(pack), vocab=str(vocab), folds_dir=str(folds), max_len=400,
                           pool_dir=str(tmp / "pools"), n_sentences=50)
    comp, tokens, info = tr.build(a, "B1", "R1", 0)
    def batches(workers):
        dl = torch.utils.data.DataLoader(tr.ExampleSet(comp, 8), batch_size=4, num_workers=workers,
                                         collate_fn=tr.collate, shuffle=False)
        return [(b[0].clone(), b[2].clone(), b[4]) for b in dl]
    b0, b2 = batches(0), batches(2)
    assert all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) and x[2] == y[2] for x, y in zip(b0, b2))


def test_b1_run_refuses_without_lists_and_timing_needs_gpu(world):
    tr, pack, vocab, folds, tmp = world
    (folds / "b_test5.json").unlink()
    assert tr.main(_args(pack, vocab, folds, tmp / "runs" / "B1_R1_seed0", "B1", "R1")) == 2
    assert tr.main(["--timing", "--minutes", "0.01", "--device", "cpu", "--points", str(pack), "--vocab", str(vocab),
                    "--folds-dir", str(folds), "--workers", "0"]) == 2
    assert tr.main(["--timing", "--minutes", "0.01", "--device", "cpu", "--smoke-model", "--points", str(pack),
                    "--vocab", str(vocab), "--folds-dir", str(folds), "--workers", "0",
                    "--pool-dir", str(tmp / "nopools")]) == 2                         # timing refusals map to 2 too


def test_timing_mode_smoke(world, capsys):
    tr, pack, vocab, folds, tmp = world
    rc = tr.main(["--timing", "--minutes", "0.03", "--device", "cpu", "--smoke-model", "--batch", "4", "--max-len", "400",
                  "--points", str(pack), "--vocab", str(vocab), "--folds-dir", str(folds), "--workers", "0",
                  "--threads", "2", "--log-every", "1", "--n-sentences", "50", "--pool-dir", str(tmp / "pools")])
    assert rc == 0
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith("TIMING ")][0]
    msg = json.loads(line[len("TIMING "):])
    assert msg["arm"] == "B1" and msg["set"] == "R1" and msg["steps_done"] >= 1


def test_grid_has_the_six_runs():
    g = _load(ROOT / "scripts/psl_sent/b_run_grid.py", "b_run_grid_for_tests")
    assert [g.run_name(*r) for r in g.RUNS] == ["B1_R1_seed0", "B1_R1_seed1", "B1_R2_seed0", "B1_R3_seed0",
                                                "B0_seed0", "B0_seed1"]
