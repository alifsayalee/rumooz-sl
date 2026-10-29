"""PakSign test (docs/ml/PAKSIGN_TEST_PLAN.md): frozen lists, the Version B grid = the J recipe, no signer leak,
and the analysis on FAKE scores (no model is ever run on PakSign here)."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"
SIGNERS = ["P1", "P2", "P3", "P4", "P5"]


def rows(name: str) -> list[dict]:
    with open(ROOT / "configs" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(name: str) -> dict:
    return yaml.safe_load((EXP / f"{name}.yaml").read_text(encoding="utf-8"))


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_frozen_word_list_and_test_set():
    used = {r["our_word_id"] for r in rows("paksign_words.csv") if r["decision"] == "use"}
    assert len(used) == 11
    test = rows("paksign_test.csv")
    assert len(test) == 273 and {r["word_id"] for r in test} == used
    assert all(r["npz_path"].startswith("paksign/") and not r["start_frame"] for r in test)
    assert sorted({r["signer"] for r in test}) == SIGNERS
    ours = {r["word_id"] for r in rows("selected_100.csv")}
    assert used <= ours


@pytest.mark.parametrize("p", SIGNERS)
def test_loso_lists_hold_out_one_signer(p):
    test = rows("paksign_test.csv")
    tr = rows(f"paksign_train_minus_{p}.csv")
    assert not [r for r in tr if r["signer"] == p or Path(r["npz_path"]).name.startswith(p + "_")]
    assert sorted(r["npz_path"] for r in tr) == sorted(r["npz_path"] for r in test if r["signer"] != p)


def test_dup_list_is_dictionary_takes_only():
    dup = rows("paksign_dup_takes.csv")
    used = {r["our_word_id"] for r in rows("paksign_words.csv") if r["decision"] == "use"}
    assert all(r["npz_path"].startswith("psl_dictionary/") and r["start_frame"] and r["end_frame"] for r in dup)
    assert {r["word_id"] for r in dup} == used and len(dup) == 20 * len(used)


def test_paksign_grid_is_the_j_recipe():
    j, g = load("m6_joint_grid"), load("paksign_grid")
    for k in ("device", "data", "loader", "train", "m5_presets", "seeds", "skip_duplicate_shots"):
        assert g[k] == j[k], k
    assert {k: v for k, v in g["paths"].items() if k != "out_dir"} == \
        {k: v for k, v in j["paths"].items() if k != "out_dir"}
    assert {k: v for k, v in g["eval"].items() if k != "extra_test_sets"} == j["eval"]
    assert g["shots"] == [2] and g["train"]["epochs"] == 200
    ref = dict(j["conditions"]["joint_stgcn_C"], shots=[2])
    assert sorted(g["conditions"]) == sorted(["pak_ctrl", "pak_dup"] + [f"pak_loso_{p}" for p in SIGNERS])
    for name, c in g["conditions"].items():
        assert {k: v for k, v in c.items() if k != "extra_train"} == ref, name
    assert "extra_train" not in g["conditions"]["pak_ctrl"]
    assert g["conditions"]["pak_dup"]["extra_train"]["pairs_csv"] == "configs/paksign_dup_takes.csv"
    for p in SIGNERS:
        assert g["conditions"][f"pak_loso_{p}"]["extra_train"]["pairs_csv"] == f"configs/paksign_train_minus_{p}.csv"
    assert g["eval"]["extra_test_sets"][0]["pairs_csv"] == "configs/paksign_test.csv"


def test_no_other_config_trains_on_paksign():
    for f in EXP.glob("*.yaml"):
        if f.stem != "paksign_grid":
            assert "paksign" not in f.read_text(encoding="utf-8"), f.name


# --------------------------------------------------------------------- analysis on fake scores


def _fake_classes():
    words = sorted({r["word_id"] for r in rows("paksign_test.csv")})
    return words + [f"x{i}" for i in range(100 - len(words))]


def _write_run(d: Path, stem: str, classes, train_clips, rng, good: float = 0.0, signer=None, suffix="paksign"):
    test = rows("paksign_test.csv")
    cid = {c: i for i, c in enumerate(classes)}
    lg = rng.normal(size=(len(test), len(classes))).astype(np.float32)
    for i, r in enumerate(test):
        if signer is None or r["signer"] == signer:
            lg[i, cid[r["word_id"]]] += good
    np.save(d / f"{stem}__{suffix}__logits.npy", lg)
    with open(d / f"{stem}__{suffix}__pred.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["word_id", "label", "npz", "start_frame", "end_frame", "correct_top1", "top5_pred_word_ids"])
        for r in test:
            w.writerow([r["word_id"], r["english_label"], Path(r["npz_path"]).name, "", "", 0, ""])
    if train_clips is not None:
        rec = {"class_order": classes, "train_clips": [f"{n}#1" for n in train_clips]}
        (d / f"{stem}.json").write_text(json.dumps(rec), encoding="utf-8")


def _fake_grid(d: Path, leak: bool = False):
    rng = np.random.default_rng(0)
    classes = _fake_classes()
    test = rows("paksign_test.csv")
    dict_clips = ["1273-book.npz"]
    for s in (0, 1, 2):
        _write_run(d, f"pak_ctrl__shots-2__seed-{s}", classes, dict_clips, rng)
        _write_run(d, f"pak_dup__shots-2__seed-{s}", classes, dict_clips, rng)
        for p in SIGNERS:
            tr = [Path(r["npz_path"]).name for r in test if r["signer"] != p]
            if leak and p == "P1":
                tr.append(next(Path(r["npz_path"]).name for r in test if r["signer"] == "P1"))
            _write_run(d, f"pak_loso_{p}__shots-2__seed-{s}", classes, dict_clips + tr, rng, good=3.0, signer=p)


def test_stats_b_on_fake_scores(tmp_path, monkeypatch):
    st = _script("paksign_stats")
    monkeypatch.setattr(st, "OUT", tmp_path / "out")
    _fake_grid(tmp_path)
    st.cmd_b(tmp_path, None)
    text = (tmp_path / "out" / "B.md").read_text(encoding="utf-8")
    assert "Decision: HELPED" in text  # the fake LOSO runs are built to be better on their held-out signer


def test_stats_b_refuses_a_signer_leak(tmp_path, monkeypatch):
    st = _script("paksign_stats")
    monkeypatch.setattr(st, "OUT", tmp_path / "out")
    _fake_grid(tmp_path, leak=True)
    with pytest.raises(AssertionError):
        st.cmd_b(tmp_path, None)


def test_stats_a_on_fake_scores(tmp_path, monkeypatch):
    st = _script("paksign_stats")
    monkeypatch.setattr(st, "OUT", tmp_path / "out")
    rng = np.random.default_rng(1)
    classes = _fake_classes()
    for fam in ("J", "asl"):
        d = tmp_path / fam
        d.mkdir()
        for s in (0, 1, 2):
            stem = f"{fam}_C__shots-2__seed-{s}"
            _write_run(d, stem, classes, None, rng, good=1.0)
            (d / f"{stem}__paksign.json").write_text(json.dumps({"class_order": classes}), encoding="utf-8")
    st.cmd_a([("J", tmp_path / "J"), ("asl", tmp_path / "asl")])
    assert "11-way top-1" in (tmp_path / "out" / "A.md").read_text(encoding="utf-8")


def test_eval_refuses_before_freeze(tmp_path, monkeypatch):
    ev = _script("paksign_eval")
    plan = tmp_path / "plan.md"
    plan.write_text("# plan\n", encoding="utf-8")
    monkeypatch.setattr(ev, "PLAN", plan)
    with pytest.raises(SystemExit):
        ev.check_frozen()
    plan.write_text("# plan\n## Addendum 2 freeze\n- `configs/paksign_test.csv` sha256 `" + "0" * 64 + "`\n",
                    encoding="utf-8")
    with pytest.raises(SystemExit):
        ev.check_frozen()
