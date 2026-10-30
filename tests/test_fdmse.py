"""FDMSE plan (docs/ml/FDMSE_PRETRAIN_PLAN.md): scripts/fdmse_prep.py, the asl_pretrain.py guards added after the
blind review (--fixed-epochs, resume identity, one resume candidate, auto-<name> preparations, manifest head tags,
signer-level official split) and kaggle_setup's refusal to pick one of two different checkpoints."""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")
pytest.importorskip("omegaconf")

from rumooz_ml import kaggle_setup as ks  # noqa: E402
from rumooz_ml.landmarks_io import save_clip_v2  # noqa: E402
from test_m6 import _args, _fake_gislr_prep, _fake_include, _load, needs_model  # noqa: E402

SPLITS = {"s0001": "train", "s0002": "train", "s0003": "val", "s0004": "test"}


def _fake_fdmse(root: Path, splits=SPLITS, n_words=3, left_handed=(), t=12):
    """fdmse_unpack.py-like tree: s00XX/s00XX_f_wNNNNNN.npz (npz v2, 1200 x 950, 30 fps) + manifest.csv."""
    rng = np.random.default_rng(0)
    rows = []
    for s, split in splits.items():
        for w in range(n_words):
            lm = np.full((t, 543, 3), np.nan, np.float32)
            base = rng.uniform(0.3, 0.7, size=(75, 3)).astype(np.float32)
            base[11, :2], base[12, :2] = (0.6, 0.4), (0.4, 0.4)       # left shoulder on the image right
            lm[:, :75] = base
            wr = 33 if s in left_handed else 54                        # the moving (dominant) hand
            lm[:, wr:wr + 21, 0] += np.linspace(0, 0.2, t)[:, None]
            lm[3:5, 33:54] = np.nan                                    # a short left-hand gap
            clip = f"{s}_f_w{w + 1:06d}"
            p = root / s / f"{clip}.npz"
            p.parent.mkdir(parents=True, exist_ok=True)
            save_clip_v2(p, lm, {"width": 1200, "height": 950, "fps": 30.0}, t_ms=np.arange(t) * 1000 / 30)
            rows.append({"signer": s, "clip": clip, "word_code": f"w{w + 1:06d}", "label": f"word{w}", "split": split,
                         "npz_path": f"fdmse_front/{s}/{clip}.npz", "n_frames": t})
    with open(root / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr_ = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr_.writeheader()
        wr_.writerows(rows)
    return root


def test_fdmse_prep_format_split_and_handedness(tmp_path):
    src = _fake_fdmse(tmp_path / "fdmse_front")
    assert _load("fdmse_prep").main(["--src", str(src), "--out", str(tmp_path / "prep")]) == 0
    man = json.loads((tmp_path / "prep/fdmse_prep_manifest.json").read_text())
    assert man["complete"] and man["tag"] == "fdmse" and man["mirror"] == "none" and man["split"] == "official"
    assert man["val_signers"] == ["s0003"] and man["n_val"] == 3 and man["n_train"] == 9
    assert man["classes"] == ["word0", "word1", "word2"] and len(man["chunks"]) == 4
    assert all(not h["mirrored"] and h["travel_rule_left_dominant_share"] == 0.0 for h in man["handedness"].values())
    with np.load(tmp_path / "prep/fdmse_prep_s0003.npz", allow_pickle=False) as z:
        assert (z["split"] == 1).all() and list(z["pid"]) == ["s0003"] * 3
        assert z["X0"].dtype == np.float16 and z["X0"].shape[1:] == (2, 27) and z["lens"].sum() == len(z["X0"])
        assert not np.allclose(z["X0"], z["X1"])                      # X1 is the mirrored clip
    ap = _load("asl_pretrain")
    xs, ys, pids, classes, rep = ap.load_prepared(tmp_path / "prep/fdmse_prep_manifest.json", "signer")
    assert len(xs) == 12 and xs[0].shape[0] == 2 and rep["mirror_mode"].startswith("none")
    assert list(rep["_split"]).count(1) == 3


def test_fdmse_prep_stops_on_a_left_dominant_signer_or_a_mixed_split(tmp_path):
    src = _fake_fdmse(tmp_path / "a", left_handed=("s0002",))
    with pytest.raises(SystemExit, match="s0002 looks left-dominant"):
        _load("fdmse_prep").main(["--src", str(src), "--out", str(tmp_path / "pa")])
    src = _fake_fdmse(tmp_path / "b")
    rows = list(csv.DictReader(open(src / "manifest.csv", encoding="utf-8")))
    rows[0]["split"] = "val"                                           # s0001 now spans train and val
    with open(src / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(SystemExit, match="spans FDMSE splits"):
        _load("fdmse_prep").main(["--src", str(src), "--out", str(tmp_path / "pb")])


@needs_model
def test_three_sources_fixed_epochs_and_resume_guards(tmp_path):
    inc = _fake_include(tmp_path / "INCLUDE", n_words=4, per_word=(4, 2))
    assert _load("include_prep").main(["--include-root", str(inc), "--out", str(tmp_path / "inc")]) == 0
    gis = _fake_gislr_prep(tmp_path / "gis")
    inp = tmp_path / "input"
    assert _load("fdmse_prep").main(["--src", str(_fake_fdmse(tmp_path / "fdmse_front")),
                                     "--out", str(inp / "rumooz-fdmse-prep")]) == 0
    ap = _load("asl_pretrain")
    out = tmp_path / "j2"
    reg = ["--repeat", "1", "3", "1", "--aug-preset", "m5", "--optimizer", "adamw", "--weight-decay", "0.05",
           "--ckpt-name", "j2_stgcn", "--input-root", str(inp), "--time-budget-h", "0", "--patience", "1000"]
    # without --fixed-epochs a zero training budget re-plans below --min-epochs and stops
    assert ap.main(_args([gis, tmp_path / "inc", "auto-fdmse"], tmp_path / "nofix", *reg)) == 1
    args = _args([gis, tmp_path / "inc", "auto-fdmse"], out, *reg, "--fixed-epochs")
    assert ap.main(args) == 0
    ck = torch.load(out / "j2_stgcn/j2_stgcn.ckpt", weights_only=False)
    assert [h["source"] for h in ck["heads"]] == ["gislr", "include", "fdmse"] and ck["num_class"] == 5 + 4 + 3
    rep = json.loads((out / "data_report.json").read_text())
    assert rep["split"][2] == {"source": "fdmse", "kind": "official (the dataset's own train / test lists)",
                               "val_signers": ["s0003"], "n_train": 9, "n_val": 3, "train_signs": 3, "val_signs": 3}
    assert [r["epoch"] for r in json.loads((out / "history.json").read_text())] == [1, 2]
    assert "--fixed-epochs: schedule stays 2 epochs" in (out / "asl_pretrain.log").read_text(encoding="utf-8")

    last = torch.load(out / "j2_stgcn_last.ckpt", weights_only=False)
    last.update(epoch=1, hist=last["hist"][:1])
    torch.save(last, out / "j2_stgcn_last.ckpt")
    args[args.index("--resume") + 1] = "auto"
    seed = args + ["--seed", "1"]
    assert ap.main(seed) == 1                                          # another seed = another run
    assert "is from another run" in (out / "asl_pretrain.log").read_text(encoding="utf-8")
    last["plan_epochs"] = 3
    torch.save(last, out / "j2_stgcn_last.ckpt")
    assert ap.main(args) == 1                                          # planned for another epoch count
    last["plan_epochs"] = 2
    torch.save(last, out / "j2_stgcn_last.ckpt")
    assert ap.main(args) == 0                                          # the same run resumes
    assert [r["epoch"] for r in json.loads((out / "history.json").read_text())] == [1, 2]

    # two candidate checkpoints under the input root and none in --out: refuse to guess
    for k in ("run_a", "run_b"):
        (inp / k).mkdir()
        shutil.copy2(out / "j2_stgcn_last.ckpt", inp / k / "j2_stgcn_last.ckpt")
    out2 = tmp_path / "j2b"
    assert ap.main([str(out2) if x == str(out) else x for x in map(str, args)]) == 1
    assert "2 j2_stgcn_last.ckpt" in (out2 / "asl_pretrain.log").read_text(encoding="utf-8")


def test_auto_name_finds_exactly_one_preparation(tmp_path):
    ap = _load("asl_pretrain")
    (tmp_path / "a").mkdir()
    (tmp_path / "a/fdmse_prep_manifest.json").write_text("{}")
    assert ap.find_prepared("auto-fdmse", tmp_path) == tmp_path / "a/fdmse_prep_manifest.json"
    (tmp_path / "b").mkdir()
    (tmp_path / "b/fdmse_prep_manifest.json").write_text("{}")
    with pytest.raises(SystemExit, match="2 fdmse_prep_manifest.json"):
        ap.find_prepared("auto-fdmse", tmp_path)
    with pytest.raises(SystemExit, match="no x_prep_manifest.json"):
        ap.find_prepared("auto-x", tmp_path)


def test_install_own_checkpoint_refuses_two_different_runs(tmp_path):
    assert {"j_s1_stgcn", "j2_stgcn", "j2_s1_stgcn", "a120_stgcn"} <= ks.OWN_CHECKPOINTS
    for k, data in (("x", b"one"), ("y", b"one")):
        (tmp_path / "in" / k).mkdir(parents=True)
        (tmp_path / "in" / k / "j2_stgcn.ckpt").write_bytes(data)
    assert ks.install_own_checkpoint(tmp_path / "in", tmp_path / "models", "j2_stgcn", log=lambda m: None).is_file()
    (tmp_path / "in/y/j2_stgcn.ckpt").write_bytes(b"two")
    with pytest.raises(ks.SetupError, match="2 different j2_stgcn.ckpt"):
        ks.install_own_checkpoint(tmp_path / "in", tmp_path / "models2", "j2_stgcn", log=lambda m: None)


def test_grid_is_the_paksign_ctrl_condition_once_per_checkpoint():
    import yaml

    g = yaml.safe_load((ROOT / "configs/experiments/fdmse/fdmse_grid.yaml").read_text(encoding="utf-8"))
    p = yaml.safe_load((ROOT / "configs/experiments/paksign_grid.yaml").read_text(encoding="utf-8"))
    assert g["name"] == "fdmse_grid" and g["paths"].pop("out_dir") == "results/fdmse_grid"
    p["paths"].pop("out_dir")
    for k in set(g) | set(p):
        if k not in ("name", "conditions"):
            assert g[k] == p[k], k
    ctrl = p["conditions"]["pak_ctrl"]
    ckpts = {n: c.pop("ckpt") for n, c in g["conditions"].items()}
    ctrl_ckpt = ctrl.pop("ckpt")
    assert all(c == ctrl for c in g["conditions"].values())
    assert ckpts["j_C"] == ctrl_ckpt == "joint_stgcn/joint_stgcn.ckpt"
    assert sorted(ckpts.values()) == sorted(f"{n}/{n}.ckpt" for n in _load("fdmse_kaggle_run").CHECKPOINTS)


def test_kernels_follow_j_recipe_and_keep_fdmse_on_one_account(tmp_path):
    kk = _load("fdmse_kaggle_kernels")
    for u in ("alifsayali", "wania1"):
        kk.main(["--user", u, "--out", str(tmp_path / u)])
    j = kk.m6k.joint_steps("joint_stgcn", "joint_stgcn_C", kk.m6k.JOINT_REG, 6.5)[0]["args"]

    def opts(args):  # option -> values
        d, key = {}, None
        for x in args:
            if x.startswith("--"):
                key = x
                d[key] = []
            else:
                d[key].append(x)
        return d

    jo = opts(j)
    for u, slug, seed, name in (("wania1", "rumooz-fdmse-j-s1", 1, "j_s1_stgcn"),
                                ("alifsayali", "rumooz-fdmse-j2", 0, "j2_stgcn"),
                                ("alifsayali", "rumooz-fdmse-j2-s1", 1, "j2_s1_stgcn"),
                                ("wania1", "rumooz-fdmse-a120", 0, "a120_stgcn")):
        folder = tmp_path / u / slug
        meta = json.loads((folder / "kernel-metadata.json").read_text())
        assert meta["is_private"] and meta["enable_gpu"] and meta["id"] == f"{u}/{slug}"
        assert any("rumooz-fdmse-prep" in d for d in meta["dataset_sources"]) == ("j2" in slug)
        o = opts(kk.pretrain_steps(*[(n, p, r, s) for sl, (_, n, p, r, s) in kk.ARMS.items() if sl == slug][0])[0]["args"])
        assert o["--seed"] == [str(seed)] and o["--ckpt-name"] == [name] and "--fixed-epochs" in o
        assert o["--epochs"] == ["120"] and o["--patience"] == ["1000"]
        for k in ("--aug-preset", "--optimizer", "--weight-decay", "--label-smoothing", "--resume", "--require-gpu"):
            assert o[k] == jo[k], k
        assert o["--prepared"][:2] == (["auto", "auto-include"] if slug != "rumooz-fdmse-a120" else ["auto"])[:2]
    assert not (tmp_path / "wania1" / "rumooz-fdmse-ft").exists()
    ft = json.loads((tmp_path / "alifsayali/rumooz-fdmse-ft/kernel-metadata.json").read_text())
    assert "alifsayali/rumooz-paksign-data" in ft["dataset_sources"] and ft["is_private"]


def test_no_config_anywhere_trains_on_paksign():
    """Stricter companion of test_paksign.test_no_other_config_trains_on_paksign (frozen by the PakSign plan, so not
    edited; it only looks at configs/experiments/*.yaml, which is why the FDMSE grid, which TESTS on PakSign, lives
    in configs/experiments/fdmse/): in every config, PakSign may appear only as a test set, never in training."""
    import yaml

    for f in (ROOT / "configs/experiments").rglob("*.yaml"):
        if f.name == "paksign_grid.yaml":
            continue
        cfg = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        for name, c in (cfg.get("conditions") or {}).items():
            assert "paksign" not in json.dumps(c.get("extra_train") or {}).lower(), (f.name, name)
        rest = {k: v for k, v in cfg.items() if k not in ("eval",)}
        assert "paksign" not in json.dumps(rest, default=str).lower().replace("paksign_grid", ""), f.name
