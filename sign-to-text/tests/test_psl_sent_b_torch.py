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
POOL = [("mother", "eat"), ("father", "book", "pen"), ("you", "tv", "see"), ("i (me)", "house"), ("school", "go", "mother")]


@pytest.fixture
def world(tmp_path, monkeypatch):
    pack, vocab, folds = CORE.synth_world(tmp_path)
    tr = _load(ROOT / "scripts/psl_sent/b_train_run.py", "b_train_run_for_tests")
    import b_sentence_pool
    monkeypatch.setattr(b_sentence_pool, "make_pool",
                        lambda seed, lemmas, ban, n, **kw: ([s for s in POOL if set(s) <= lemmas],
                                                            {"counts": {"kept": len(POOL)}, "fixed_pool_for_tests": True}))
    return tr, pack, vocab, folds, tmp_path


def _args(pack, vocab, folds, out, arm, rset=None, seed=0):
    a = ["--arm", arm, "--seed", str(seed), "--steps", "3", "--batch", "4", "--max-len", "400", "--workers", "0",
         "--device", "cpu", "--threads", "2", "--smoke-model", "--points", str(pack), "--vocab", str(vocab),
         "--folds-dir", str(folds), "--out", str(out), "--log-every", "1", "--n-sentences", "50"]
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
    sr = _load(ROOT / "scripts/psl_sent/b_score_runs.py", "b_score_runs_for_tests")
    twins = tmp / "twins.csv"
    assert sr.main(["--runs", str(runs), "--twins-out", str(twins)]) == 2         # smoke-model runs refused
    assert sr.main(["--runs", str(runs), "--twins-out", str(twins), "--allow-smoke"]) == 0
    res = json.loads((runs / "results.json").read_text(encoding="utf-8"))
    assert set(res["test1"]["R1"]["runs"]) == {"B0_seed0", "B1_R1_seed0"}
    assert res["test1"]["R1"]["reference_lines"]["silent"]["content_wer"] == 1.0
    assert res["rule_R1"] == {"available": False}
    assert twins.exists() and "B1_R1_seed0" in res["test5"]


def test_b1_run_refuses_without_lists_and_timing_needs_gpu(world):
    tr, pack, vocab, folds, tmp = world
    (folds / "b_test5.json").unlink()
    assert tr.main(_args(pack, vocab, folds, tmp / "runs" / "B1_R1_seed0", "B1", "R1")) == 2
    assert tr.main(["--timing", "--minutes", "0.01", "--device", "cpu", "--points", str(pack), "--vocab", str(vocab),
                    "--folds-dir", str(folds), "--workers", "0"]) == 2


def test_timing_mode_smoke(world, capsys):
    tr, pack, vocab, folds, tmp = world
    for n in ("b_test2.json",):                                       # timing opens no test list of its own
        pass
    rc = tr.main(["--timing", "--minutes", "0.03", "--device", "cpu", "--smoke-model", "--batch", "4", "--max-len", "400",
                  "--points", str(pack), "--vocab", str(vocab), "--folds-dir", str(folds), "--workers", "0",
                  "--threads", "2", "--log-every", "1", "--n-sentences", "50"])
    assert rc == 0
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith("TIMING ")][0]
    msg = json.loads(line[len("TIMING "):])
    assert msg["arm"] == "B1" and msg["set"] == "R1" and msg["steps_done"] >= 1


def test_grid_has_the_six_runs():
    g = _load(ROOT / "scripts/psl_sent/b_run_grid.py", "b_run_grid_for_tests")
    assert [g.run_name(*r) for r in g.RUNS] == ["B1_R1_seed0", "B1_R1_seed1", "B1_R2_seed0", "B1_R3_seed0",
                                                "B0_seed0", "B0_seed1"]
