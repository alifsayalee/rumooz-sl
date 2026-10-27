"""M7: configs equal the rung C reference except the experiment, frozen INCLUDE word list, extra training clips."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"

PREREGISTERED = sorted("""beautiful black blue book boy brother brown cow daughter doctor dog evening friday girl good grey
house husband library minute month morning mother new night pen pencil pink red school science sister son student
teacher today tomorrow university we week white wife year yellow you""".split())


def load(name: str) -> dict:
    return yaml.safe_load((EXP / f"{name}.yaml").read_text(encoding="utf-8"))


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_m7_grid_is_the_m6a_rung_c_recipe():
    m6, m7 = load("m6a_grid"), load("m7_grid")
    for k in ("device", "data", "loader", "train", "m5_presets", "seeds", "skip_duplicate_shots"):
        assert m7[k] == m6[k], k
    assert {k: v for k, v in m7["paths"].items() if k != "out_dir"} == \
        {k: v for k, v in m6["paths"].items() if k != "out_dir"}
    assert m7["train"]["epochs"] == 200  # the M6a pilot choice for asl_stgcn_C, fixed in advance
    assert m7["shots"] == [2] and m7["seeds"] == [0, 1, 2]
    ref = m6["conditions"]["asl_stgcn_C"]
    for name, c in m7["conditions"].items():
        for k in ("kind", "config", "ckpt", "head_init", "train"):
            assert c[k] == ref[k], (name, k)
    assert set(m7["conditions"]) == {"m7_ctrl", "m7_add_hfad", "m7_add_hassan", "m7_inc_all", "m7_inc_run1"}
    assert "extra_train" not in m7["conditions"]["m7_ctrl"]
    assert m7["eval"]["test_on"] == "hfad" and m7["eval"]["extra_test_sets"][0]["name"] == "hassan"


def test_include_word_list_is_frozen_and_exact():
    rows = list(csv.DictReader(open(EXP / "m7_include_words.csv", encoding="utf-8")))
    assert len(rows) == 45 and len({r["word_id"] for r in rows}) == 45
    assert sorted(r["psl_label"].replace("?", "").lower() for r in rows) == PREREGISTERED
    for r in rows:  # exact label match with the INCLUDE folder name minus its "N. " prefix
        assert r["include_folder"].split("/")[1].split(". ", 1)[1].lower() == r["psl_label"].replace("?", "").lower()
    assert not any(r["psl_label"].lower() == "airplane" for r in rows)  # no synonyms ("plane")
    pairs = {r["word_id"]: r["english_label"] for r in csv.DictReader(open(ROOT / "configs/test_pairs_100.csv",
                                                                             encoding="utf-8"))}
    assert all(pairs[r["word_id"]] == r["psl_label"] for r in rows)


def test_include_word_list_matches_the_rule_on_the_real_data_if_present():
    m = _script("m7_include_prep")
    root = ROOT / "data" / "external" / "openhands_poses" / "INCLUDE"
    if not (root / "Pose_Signs").is_dir():
        pytest.skip("INCLUDE poses not present")
    got = m.compute_word_list(root, ROOT / "configs/test_pairs_100.csv")
    assert [(r["word_id"], r["include_folder"]) for r in got] == \
        [(r["word_id"], r["include_folder"]) for r in m.read_word_list()]


def test_signer_session_runs():
    m = _script("m7_include_prep")
    assert m.run_ids([2978, 2979, 2980, 3002, 3003, 3004, 8560]) == [0, 0, 0, 1, 1, 1, 2]
    assert m.run_ids([3003, 2978, 3002, 2979]) == [1, 0, 1, 0]
    assert m.video_number("Animals/1. Dog/MVI_2978.MOV") == 2978


def _fake_prepared(path: Path) -> None:
    lens = np.array([5, 3, 4], dtype=np.int32)
    X = np.arange(lens.sum() * 54, dtype=np.float32).reshape(-1, 2, 27)
    np.savez(path, X=X, lens=lens, offsets=np.array([0, 5, 8]), word_id=np.array(["10", "10", "11"]),
             label=np.array(["dog", "dog", "cow"]), files=np.array(["a/1.MOV", "a/2.MOV", "b/7.MOV"]),
             first_of_run=np.array([True, False, True]))


def test_prepared_npz_examples(tmp_path):
    pytest.importorskip("torch")
    from rumooz_ml import extra_train as xt

    p = tmp_path / "inc.npz"
    _fake_prepared(p)
    ex = xt.load_prepared_npz(p)
    assert [e.word_id for e in ex] == ["10", "10", "11"]
    assert [tuple(e.x.shape) for e in ex] == [(2, 5, 27), (2, 3, 27), (2, 4, 27)]
    z = np.load(p)
    assert np.array_equal(ex[1].x.numpy(), z["X"][5:8].transpose(1, 0, 2))
    assert ex[0].x.dtype.is_floating_point and str(ex[0].x.dtype) == "torch.float32"
    run1 = xt.load_extra_train({"name": "r1", "kind": "prepared_npz", "path": str(p), "first_of_run_only": True},
                               tmp_path, tmp_path, None, log=lambda *_: None)
    assert run1["n"] == 2 and run1["words"] == ["10", "11"]
    full = xt.load_extra_train({"name": "a", "kind": "prepared_npz", "path": str(p)}, tmp_path, tmp_path, None,
                               log=lambda *_: None)
    assert full["n"] == 3 and full["hash"] != run1["hash"]


def test_run_one_appends_extra_train_clips(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from rumooz_ml import openhands_compat as oh
    from rumooz_ml import train as tr
    from rumooz_ml.dataset import Example

    cfg_yaml = oh.OPENHANDS_DIR / "examples" / "configs" / "include" / "st_gcn.yaml"
    if not cfg_yaml.exists():
        pytest.skip("third_party/OpenHands not cloned")
    rng = np.random.default_rng(0)
    mk = (lambda w, k, src: Example(str(w), str(w), src, tmp_path / f"{src}{w}_{k}.npz", 0, 1, k,
                                    x=torch.tensor(rng.normal(size=(2, 12, 27)), dtype=torch.float32)))
    pool = [mk(w, k, "psl_dictionary") for w in range(3) for k in (1, 2)]
    test = [mk(w, 1, "hfad") for w in range(3)]
    extra = {"name": "x", "hash": "abc", "examples": [mk(0, 9, "include"), mk(1, 9, "include")]}
    spec = {"kind": "openhands", "config": str(cfg_yaml), "ckpt": None}
    cfg = tr.TrainConfig(epochs=1, batch_size=4, augment=False, log_every=0)
    res = tr.run_one("c", spec, 1, 0, pool, test, ["0", "1", "2"], cfg, tmp_path, out_dir=tmp_path,
                     device=torch.device("cpu"), log=lambda *_: None, extra_train=extra)
    assert res["n_train"] == 5 and res["n_train_main"] == 3 and res["n_extra_train"] == 2
    rec = json.loads((tmp_path / "c__shots-1__seed-0.json").read_text(encoding="utf-8"))
    assert rec["extra_train_name"] == "x" and sum("include" in c for c in rec["train_clips"]) == 2
    with pytest.raises(ValueError):
        tr.run_one("d", spec, 1, 0, pool, test, ["0", "1"], cfg, tmp_path, device=torch.device("cpu"),
                   log=lambda *_: None, extra_train={"name": "y", "hash": "", "examples": [mk(2, 9, "include")]})
    # without extra_train: unchanged keys
    res0 = tr.run_one("e", spec, 1, 0, pool, test, ["0", "1", "2"], cfg, tmp_path, device=torch.device("cpu"),
                      log=lambda *_: None)
    assert res0["n_train"] == 3 and "n_extra_train" not in res0


def test_m7_kernel_builder_writes_a_parsing_private_gpu_kernel(tmp_path):
    m = _script("m7_kaggle_kernels")
    m.main(["--user", "someone", "--out", str(tmp_path)])
    meta = json.loads((tmp_path / "kernel_m7" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["is_private"] and meta["enable_gpu"] and meta["id"] == "someone/rumooz-m7"
    assert "someone/rumooz-m7-data" in meta["dataset_sources"]
    assert meta["kernel_sources"] == ["someone/rumooz-m4-asl-pretrain"]
    code = (tmp_path / "kernel_m7" / "rumooz_m7.py").read_text(encoding="utf-8")
    compile(code, "k.py", "exec")
    assert "m7_kaggle_run.py" in code and "HARD_STOP_H = 5.0" in code
