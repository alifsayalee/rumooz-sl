"""Stage-A sentence code, torch part: model shapes and size, CTC greedy decoding, and a TINY end-to-end run
(2-layer width-32 model, a synthetic pack of 21 clips, a few steps on CPU) through train_run.py and
score_runs.py, including the leak guard at run level and the timing mode without test lists."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml.psl_sent import schema as S  # noqa: E402
from rumooz_ml.psl_sent.features import FEAT_DIM  # noqa: E402
from rumooz_ml.psl_sent.folds import RealSentence, write_guard_files  # noqa: E402
from rumooz_ml.psl_sent.model import SignCTC, greedy_decode, n_params, out_lengths  # noqa: E402
from rumooz_ml.psl_sent.pack import RawClip, write_pack  # noqa: E402

torch.set_num_threads(2)


def _load(name):
    spec = importlib.util.spec_from_file_location(f"psl_{name}", ROOT / "scripts" / "psl_sent" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ model
def test_model_size_and_shapes():
    m = SignCTC(775)
    assert 5_000_000 <= n_params(m) <= 6_000_000
    m.eval()
    x = torch.randn(2, 37, FEAT_DIM)
    lens = torch.tensor([37, 20])
    with torch.no_grad():
        logits, ol = m(x, lens)
        rec = m.reconstruct(x, lens)
    assert logits.shape == (2, 19, 776)
    assert ol.tolist() == [19, 10] and out_lengths(torch.tensor([1, 2, 3])).tolist() == [1, 1, 2]
    assert rec.shape == (2, 38, FEAT_DIM)


def test_padding_does_not_change_the_output():
    torch.manual_seed(0)
    m = SignCTC(10, d_model=32, n_layers=2, n_heads=2, ff=64).eval()
    a = torch.randn(1, 21, FEAT_DIM)
    padded = torch.cat([a, torch.zeros(1, 9, FEAT_DIM)], 1)
    with torch.no_grad():
        la, _ = m(a, torch.tensor([21]))
        lb, _ = m(padded, torch.tensor([21]))
    assert torch.allclose(la[0], lb[0, :la.shape[1]], atol=1e-5)


def test_greedy_ctc_decoding_collapses_repeats_and_blanks():
    best = [0, 3, 3, 0, 3, 5, 5, 0, 2]
    logits = torch.full((1, len(best), 6), -5.0)
    for t, k in enumerate(best):
        logits[0, t, k] = 5.0
    assert greedy_decode(logits, torch.tensor([9])) == [[3, 3, 5, 2]]
    assert greedy_decode(logits, torch.tensor([3])) == [[3]]          # only the first 3 steps are real


# ------------------------------------------------------------------ tiny end-to-end
GLOSSES = ["g0", "g1", "g2", "g3", "g4", "s0", "s1"]
REAL = [RealSentence("s0", ["g0", "g1"]), RealSentence("s1", None)]


def _raw(signer, gloss, k):
    t = 24 + k % 9
    fps = 25.0 if signer == "hfad_m1" else 30.0
    rng = np.random.default_rng(k)
    xy = np.full((t, 75, 2), np.nan, np.float32)
    base = np.array([[0.5, 0.25], [0.6, 0.4], [0.4, 0.4], [0.65, 0.55], [0.35, 0.55], [0.62, 0.7], [0.38, 0.7]],
                    np.float32)
    for j, p in enumerate((0, 11, 12, 13, 14, 15, 16)):
        xy[:, p] = base[j]
    wave = (np.sin(np.arange(t) / 3.0 + k) * 0.05).astype(np.float32)
    xy[:, 54:75] = np.array([0.38, 0.6], np.float32) + rng.uniform(0, 0.05, (21, 2)).astype(np.float32)
    xy[:, 54:75, 1] += wave[:, None]
    if k % 3:
        xy[:, 33:54] = np.array([0.62, 0.7], np.float32) + rng.uniform(0, 0.05, (21, 2)).astype(np.float32)
    return RawClip(S.clip_key(signer, gloss), signer, gloss, S.clip_relpath(signer, gloss), xy,
                   np.ones((t, 33), np.float32), np.arange(t) * 1000.0 / fps, fps, 1080, 1920, 4, t - 5, k % 4 != 0)


@pytest.fixture
def env(tmp_path):
    recs = [_raw(s, g, k) for k, (s, g) in enumerate((s, g) for s in S.SIGNERS for g in GLOSSES)]
    pack = tmp_path / "pack.npz"
    write_pack(pack, recs, {"test": True})
    folds = tmp_path / "folds"
    write_guard_files(folds, GLOSSES, REAL)
    mtl = _load("make_test_lists")
    vocab = ["g0", "g1", "g2", "g3", "g4"]
    for fold in (1, 2, 3):
        (folds / S.f_tests(fold)).write_text(json.dumps(mtl.test_lists(fold, vocab, REAL)), encoding="utf-8")
        test = S.FOLD_TEST_SIGNER[fold]
        with open(folds / S.f_test2(fold), "w", encoding="utf-8") as f:
            for i, (kind, gl) in enumerate((("written", ["g2", "g3"]), ("random", ["g4", "g0", "g1"]))):
                f.write(json.dumps({"id": f"{kind[0]}{i:04d}", "kind": kind, "signer": test, "ref": gl,
                                    "keys": [S.clip_key(test, g) for g in gl]}) + "\n")
    sents = tmp_path / "sent.jsonl"
    sents.write_text("\n".join(json.dumps({"lemmas": g}) for g in
                               (["g2", "g3"], ["g0", "g1"], ["g4", "g2", "g1"], ["g9", "g1"])), encoding="utf-8")
    return pack, folds, sents, tmp_path


def _args(pack, folds, sents, out, arm="S", fold=1, seed=0, steps=3):
    return ["--arm", arm, "--fold", str(fold), "--seed", str(seed), "--steps", str(steps), "--batch", "2",
            "--max-len", "400", "--device", "cpu", "--smoke-model", "--points", str(pack), "--folds-dir", str(folds),
            "--sentences", str(sents), "--out", str(out), "--log-every", "1", "--threads", "2", "--workers", "0"]


def test_tiny_runs_write_raw_outputs_only_and_score(env, capsys):
    pack, folds, sents, tmp = env
    tr = _load("train_run")
    runs = tmp / "runs"
    for arm in ("S", "SM", "W", "R"):
        assert tr.main(_args(pack, folds, sents, runs / f"{arm}_fold1_seed0", arm=arm)) == 0
    d = runs / "S_fold1_seed0"
    assert sorted(p.name for p in d.iterdir()) == ["decoded.jsonl", "done.json", "inputs.json", "loss_curve.csv",
                                                   "settings.json"]
    rows = [json.loads(x) for x in (d / "decoded.jsonl").read_text(encoding="utf-8").splitlines()]
    by = {}
    for r in rows:
        by[r["test"]] = by.get(r["test"], 0) + 1
    assert by == {"test1": 1, "test1_unscored": 1, "test4": 2, "test3": 5, "test2_written": 1, "test2_random": 1}
    assert all(isinstance(r["hyp"], list) for r in rows)
    assert all(r["signer"] == "hfad_m1" for r in rows if r["test"] != "test4")
    assert all("wer" not in r for r in rows)
    st = json.loads((d / "settings.json").read_text(encoding="utf-8"))
    assert st["sentence_counts"]["banned"] == 1 and st["sentence_counts"]["no_sign"] == 1
    assert st["sentence_counts"]["contained_runs"] == {"g0 g1": 0}
    assert st["redraw_counts"] == {"ctc_redrawn_too_long": 0}
    curve = (runs / "SM_fold1_seed0" / "loss_curve.csv").read_text(encoding="utf-8").splitlines()
    assert any(x.startswith("pretrain,3,") for x in curve) and any(x.startswith("ctc,3,") for x in curve)
    assert tr.main(_args(pack, folds, sents, d)) == 0                      # resumable: already done
    sr = _load("score_runs")
    assert sr.main(["--runs", str(runs), "--boot", "200"]) == 2             # refuses smoke-model runs
    for sub in runs.iterdir():                                             # same outputs without the flag
        p = sub / "settings.json"
        s = json.loads(p.read_text(encoding="utf-8"))
        s["smoke_model"] = False
        p.write_text(json.dumps(s), encoding="utf-8")
    assert sr.main(["--runs", str(runs), "--boot", "200"]) == 0
    res = json.loads((runs / "results.json").read_text(encoding="utf-8"))
    assert "W_fold2_seed0" in res["runs_missing"]
    assert res["contained_runs"]["S_fold1_seed0"] == {"g0 g1": 0}
    assert "different framing" in (runs / "RESULTS.md").read_text(encoding="utf-8")


def test_run_refuses_before_training_without_test_lists(env):
    pack, folds, sents, tmp = env
    (folds / S.f_test2(1)).unlink()
    tr = _load("train_run")
    out = tmp / "runs" / "S_fold1_seed0"
    assert tr.main(_args(pack, folds, sents, out)) == 2
    assert not (out / "done.json").exists() and not (out / "decoded.jsonl").exists()


def test_timing_refuses_cpu_without_smoke_model(env):
    pack, folds, sents, tmp = env
    tr = _load("train_run")
    assert tr.main(["--timing", "--minutes", "0.01", "--device", "cpu", "--points", str(pack),
                    "--folds-dir", str(folds), "--sentences", str(sents), "--workers", "0"]) == 2


def test_run_stops_on_leak_guard(env):
    pack, folds, sents, tmp = env
    p = folds / S.f_forbidden(1)
    p.write_text(p.read_text(encoding="utf-8") + f"{S.clip_key('person205', 'g2')}\t{S.clip_relpath('person205', 'g2')}\n",
                 encoding="utf-8")
    tr = _load("train_run")
    out = tmp / "runs" / "S_fold1_seed0"
    assert tr.main(_args(pack, folds, sents, out)) == 4
    f = json.loads((out / "failed.json").read_text(encoding="utf-8"))
    assert f["leak_guard"] and "ForbiddenFileError" in f["error"]
    assert not (out / "done.json").exists()


def test_timing_mode_needs_no_test_lists(env, capsys):
    pack, folds, sents, tmp = env
    for fold in (1, 2, 3):
        (folds / S.f_tests(fold)).unlink()
        (folds / S.f_test2(fold)).unlink()
    tr = _load("train_run")
    rc = tr.main(["--timing", "--minutes", "0.03", "--batch", "2", "--max-len", "400", "--device", "cpu",
                  "--smoke-model", "--points", str(pack), "--folds-dir", str(folds), "--sentences", str(sents),
                  "--threads", "2", "--log-every", "1", "--workers", "0"])
    assert rc == 0
    out = capsys.readouterr().out
    line = [x for x in out.splitlines() if x.startswith("TIMING ")][0]
    msg = json.loads(line[len("TIMING "):])
    assert msg["steps_done"] >= 1 and msg["steps_per_second"] > 0 and msg["fold"] == 1 and msg["arm"] == "S"


def test_grid_has_13_runs():
    rg = _load("run_grid")
    runs = rg.grid_runs()
    assert len(runs) == 13 and len(set(runs)) == 13 and ("S", 1, 1) in runs
    a2 = rg.grid_runs("A2")
    assert sorted(a2) == sorted([(x, f, 0) for x in ("S2", "S2M") for f in (1, 2, 3)] + [("S2", 1, 1)])


def test_tiny_stage_a2_runs(env):
    pack, folds, sents, tmp = env
    tr = _load("train_run")
    runs = tmp / "runs_a2"
    for arm in ("S2", "S2M"):
        assert tr.main(_args(pack, folds, sents, runs / f"{arm}_fold1_seed0", arm=arm)) == 0
        d = runs / f"{arm}_fold1_seed0"
        st = json.loads((d / "settings.json").read_text(encoding="utf-8"))
        tc = st["tight_cut"]
        assert tc["clips"] == 10 and tc["tight"] + tc["fallback"] + tc["segment_not_ok"] == 10
        assert (d / "done.json").exists() and (d / "decoded.jsonl").exists()
    curve = (runs / "S2M_fold1_seed0" / "loss_curve.csv").read_text(encoding="utf-8")
    assert "pretrain,3," in curve and "ctc,3," in curve
    st = json.loads((runs / "S2_fold1_seed0" / "settings.json").read_text(encoding="utf-8"))
    assert "sentences" in json.loads((runs / "S2_fold1_seed0" / "inputs.json").read_text(encoding="utf-8"))
    assert st["sentence_counts"]["contained_runs"] == {"g0 g1": 0}
