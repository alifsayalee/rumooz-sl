"""M6: INCLUDE preparation in the GISLR (asl_prep) format, the opt-in multi-source / subset / regularised pretraining
options of scripts/asl_pretrain.py, the M6 configs and the Kaggle wrapper.

Backward compatibility: with every M6 option off, asl_pretrain.py must train exactly as at commit 683c5ef (the code
that produced the M4 asl_stgcn checkpoint): checked bit for bit on synthetic data (CPU, 2 epochs)."""
import importlib.util
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "683c5ef"
torch = pytest.importorskip("torch")
pytest.importorskip("omegaconf")
from rumooz_ml import openhands_compat as oh  # noqa: E402

STGCN_DIR = ROOT / "models/openhands/include_stgcn"
needs_model = pytest.mark.skipif(not (STGCN_DIR / "include/st_gcn/config.yaml").exists() or not oh.OPENHANDS_DIR.exists(),
                                 reason="include_stgcn config / OpenHands not available")
LOADER = {"target_fps": 25.0, "max_gap_s": 0.0, "canvas_aspect": 16 / 9, "missing_xy": [-3.78, -2.94]}


def _load(name, path=None):
    spec = importlib.util.spec_from_file_location(name, path or ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------
# synthetic data
# ---------------------------------------------------------------------------------------------

def _fake_include(root: Path, n_words=3, per_word=(3, 1), left_handed=False):
    """INCLUDE-like tree: Pose_Signs/<cat>/<word>/<video>.pkl (x * 1080, y * 1920, missing = 0) + split CSVs."""
    rng = np.random.default_rng(0)
    (root / "Train_Test_Split").mkdir(parents=True)
    rows = {"train_include.csv": [], "test_include.csv": []}
    vid = 100
    for w in range(n_words):
        word_dir = f"{w + 1}. word{w}"
        for split, n in zip(rows, per_word):
            for _ in range(n):
                t = 12
                k = np.zeros((t, 75, 3), np.float32)
                base = rng.uniform(0.3, 0.7, size=(75, 2)).astype(np.float32)
                base[11], base[12] = (0.6, 0.4), (0.4, 0.4)          # left shoulder on the image right
                k[:, :, :2] = base
                wr = 54 if not left_handed else 33                    # moving hand
                k[:, wr:wr + 21, 0] += np.linspace(0, 0.2, t)[:, None]
                k[3:5, 33:54] = 0                                     # a short left-hand gap
                k[..., 0] *= 1080
                k[..., 1] *= 1920
                p = root / "Pose_Signs" / "Cat" / word_dir / f"MVI_{vid}.pkl"
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "wb") as f:
                    pickle.dump({"keypoints": k, "confidences": np.ones((t, 75), np.float32),
                                 "vid_shape": (1080, 1920)}, f)
                rows[split].append(f"Cat,{w + 1}.word{w},MVI_{vid}.MOV,Cat/{word_dir}/MVI_{vid}.MOV")
                vid += 1
    for name, r in rows.items():
        (root / "Train_Test_Split" / name).write_text("Category,Word,Video,FilePath\n" + "\n".join(r) + "\n")
    return root


def _fake_gislr_prep(out: Path, n_signers=4, n_classes=5, per=3, seed=1):
    """asl_prep.py-format chunk + manifest with random (2, T, 27) clips (T 5-9)."""
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True)
    ys, pids, xs = [], [], []
    for s in range(n_signers):
        for c in range(n_classes):
            for _ in range(per):
                xs.append(rng.normal(size=(2, int(rng.integers(5, 10)), 27)).astype(np.float16))
                ys.append(c)
                pids.append(str(1000 + s))
    lens = np.array([x.shape[1] for x in xs], np.int32)
    X0 = np.concatenate([x.transpose(1, 0, 2) for x in xs])
    np.savez(out / "asl_prep_chunk_000.npz", idx=np.arange(len(xs)), y=np.array(ys, np.int16), pid=np.array(pids),
             lens=lens, nl=np.zeros(len(xs), np.int32), nr=np.ones(len(xs), np.int32),
             nraw=lens, X0=X0, X1=-X0, errors="[]")
    (out / "asl_prep_manifest.json").write_text(json.dumps(
        {"complete": True, "chunks": ["asl_prep_chunk_000.npz"], "classes": [f"sign{c}" for c in range(n_classes)],
         "loader": LOADER, "n_missing_files": 0}))
    return out


# ---------------------------------------------------------------------------------------------
# include_prep.py
# ---------------------------------------------------------------------------------------------

@needs_model
def test_include_prep_writes_the_asl_prep_format_with_official_split_and_no_mirror(tmp_path):
    inc = _fake_include(tmp_path / "INCLUDE")
    prep = _load("include_prep")
    out = tmp_path / "prep"
    assert prep.main(["--include-root", str(inc), "--out", str(out)]) == 0
    man = json.loads((out / "include_prep_manifest.json").read_text())
    assert man["complete"] and man["split"] == "official" and man["mirror"] == "none"
    assert man["n_train"] == 9 and man["n_val"] == 3 and man["classes"] == ["1.word0", "2.word1", "3.word2"]
    assert man["loader"] == LOADER
    assert man["handedness"]["travel_rule_left_dominant_share"] == 0.0
    with np.load(out / "include_prep_chunk_000.npz") as z:
        assert set(z.files) >= {"idx", "y", "pid", "lens", "nl", "nr", "X0", "X1", "split"}
        assert z["X0"].shape[1:] == (2, 27) and z["X0"].dtype == np.float16
        assert z["split"].tolist() == [0] * 9 + [1] * 3   # train_include.csv rows, then test_include.csv
    ap = _load("asl_pretrain")
    for mode in ("signer", "all"):   # the manifest's "mirror": "none" wins over any --mirror
        xs, ys, pids, classes, rep = ap.load_prepared(out / "include_prep_manifest.json", mode)
        assert rep["mirror_mode"].startswith("none") and not any(s["mirrored"] for s in rep["signers"].values())
        assert rep["_split"].tolist() == [0] * 9 + [1] * 3 and ys == [0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 1, 2]
    # the clip equals train_include_sanity.py's `normalised` preparation (the one that reproduced 91%)
    from dataclasses import replace

    from rumooz_ml import dataset as ds
    sanity = _load("train_include_sanity")
    x_ref, _ = sanity.prepare(sorted((inc / "Pose_Signs").rglob("MVI_100.pkl"))[0], "normalised")
    ref = x_ref.numpy()
    cfg = replace(ds.LoaderConfig(), **{**LOADER, "missing_xy": tuple(LOADER["missing_xy"])})
    lm, w, h = prep.pickle_to_lm(sorted((inc / "Pose_Signs").rglob("MVI_100.pkl"))[0])
    x_m, _ = ds.prepare_clip(lm, 25.0, w, h, cfg=cfg)
    present = ~((x_m[0] == -3.78) & (x_m[1] == -2.94)).numpy()
    assert np.allclose(x_m.numpy()[:, present], ref[:, present], atol=1e-5)   # identical where points exist
    assert np.allclose(xs[0], x_m.numpy(), atol=2e-3)                         # stored (float16) = prepared clip


def test_include_prep_on_the_real_split_files_if_present():
    split = ROOT / "data/external/openhands_poses/INCLUDE/Train_Test_Split"
    if not split.exists():
        pytest.skip("INCLUDE pose pickles not downloaded")
    prep = _load("include_prep")
    tr, sk_tr = prep.read_split(split / "train_include.csv", split.parent / "Pose_Signs")
    te, sk_te = prep.read_split(split / "test_include.csv", split.parent / "Pose_Signs")
    assert (len(tr), len(te)) == (3468, 816) and (sk_tr, sk_te) == (7, 1)
    assert not {p for p, *_ in tr} & {p for p, *_ in te}                     # no clip in both splits


# ---------------------------------------------------------------------------------------------
# asl_pretrain.py: subset, multi-source, backward compatibility
# ---------------------------------------------------------------------------------------------

def test_subset_train_is_balanced_over_signers_and_seeded():
    ap = _load("asl_pretrain")
    pids, ys = [], []
    for s in range(10):
        for c in range(4):
            for _ in range(5):
                pids.append(str(s))
                ys.append(c)
    idx = list(range(len(ys)))
    sub, signers = ap.subset_train(idx, ys, pids, n_signers=3, per_class=6, seed=0)
    assert len(signers) == 3 and {pids[i] for i in sub} == set(signers)
    assert all(sum(ys[i] == c for i in sub) == 6 for c in range(4))
    for c in range(4):   # round-robin: 6 per class over 3 signers = 2 each
        assert sorted(sum(1 for i in sub if ys[i] == c and pids[i] == s) for s in signers) == [2, 2, 2]
    assert ap.subset_train(idx, ys, pids, 3, 6, 0) == (sub, signers)
    assert ap.subset_train(idx, ys, pids, 3, 6, 1) != (sub, signers)


def _args(prep_dirs, out, *extra):
    return ["--prepared", *map(str, prep_dirs), "--out", str(out), "--epochs", "2", "--workers", "0",
            "--batch-size", "4", "--val-signers", "1", "--resume", "no", "--no-amp",
            "--models-root", str(ROOT / "models/openhands"), *extra]


@needs_model
def test_default_pretraining_is_bit_identical_to_m4_code(tmp_path):
    """No M6 option: the training loop, split, mirroring and checkpoint equal those of commit 683c5ef."""
    try:
        old_src = subprocess.check_output(["git", "show", f"{BASE_COMMIT}:scripts/asl_pretrain.py"], cwd=ROOT)
    except Exception:
        pytest.skip("git history not available")
    old_path = tmp_path / "old" / "scripts" / "asl_pretrain_m4.py"
    old_path.parent.mkdir(parents=True)
    old_path.write_bytes(old_src)
    sys.path.insert(0, str(ROOT))
    prep = _fake_gislr_prep(tmp_path / "prep")
    new = _load("asl_pretrain")
    old = _load("asl_pretrain_m4", old_path)
    assert old.main(_args([prep], tmp_path / "a")[:0] + ["--prepared", str(prep), *_args([prep], tmp_path / "a")[2:]]) == 0
    assert new.main(_args([prep], tmp_path / "b")) == 0
    ha = json.loads((tmp_path / "a/history.json").read_text())
    hb = json.loads((tmp_path / "b/history.json").read_text())
    drop = ("seconds",)
    assert [{k: v for k, v in h.items() if k not in drop} for h in ha] == \
           [{k: v for k, v in h.items() if k not in drop} for h in hb]
    ca = torch.load(tmp_path / "a/asl_stgcn/asl_stgcn.ckpt", weights_only=False)
    cb = torch.load(tmp_path / "b/asl_stgcn/asl_stgcn.ckpt", weights_only=False)
    assert ca["state_dict"].keys() == cb["state_dict"].keys()
    assert all(torch.equal(ca["state_dict"][k], cb["state_dict"][k]) for k in ca["state_dict"])
    assert ca["classes"] == cb["classes"] and ca["split"]["val_signers"] == cb["split"]["val_signers"]
    assert (tmp_path / "b/asl_stgcn_last.ckpt").exists()
    ra = json.loads((tmp_path / "a/data_report.json").read_text())
    rb = json.loads((tmp_path / "b/data_report.json").read_text())
    assert ra["split"] == {k: v for k, v in rb["split"].items()} and ra["signers"] == rb["signers"]


@needs_model
def test_joint_pretraining_heads_resume_and_head_swap(tmp_path):
    inc = _fake_include(tmp_path / "INCLUDE", n_words=4, per_word=(4, 2))
    assert _load("include_prep").main(["--include-root", str(inc), "--out", str(tmp_path / "inc")]) == 0
    gis = _fake_gislr_prep(tmp_path / "gis")
    ap = _load("asl_pretrain")
    out = tmp_path / "joint"
    reg = ["--repeat", "1", "2", "--aug-preset", "m5", "--optimizer", "adamw", "--weight-decay", "0.05",
           "--ckpt-name", "joint_stgcn"]
    args = _args([gis, tmp_path / "inc"], out, *reg)
    assert ap.main(args) == 0
    ck = torch.load(out / "joint_stgcn/joint_stgcn.ckpt", weights_only=False)
    assert ck["num_class"] == 5 + 4 and ck["heads"] == [{"source": "gislr", "offset": 0, "n_classes": 5},
                                                        {"source": "include", "offset": 5, "n_classes": 4}]
    assert ck["classes"][0] == "gislr:sign0" and ck["classes"][5] == "include:1.word0"
    assert ck["train_cfg"]["hand_drop_p"] == 0.5 and ck["train_cfg"]["mirror_p"] == 0.0
    st = json.loads((out / "status.json").read_text())
    assert st["n_train"] == 3 * 15 + 2 * 16 and st["state"] == "done" and "best_val_top1" in st
    h = json.loads((out / "history.json").read_text())
    assert [r["epoch"] for r in h] == [1, 2] and {"val_top1_gislr", "val_top1_include"} <= set(h[0])
    assert h[0]["val_top1"] == pytest.approx((h[0]["val_top1_gislr"] + h[0]["val_top1_include"]) / 2)
    # resume: make the last checkpoint look like a session that stopped after epoch 1; epoch 2 is trained again
    last = torch.load(out / "joint_stgcn_last.ckpt", weights_only=False)
    last.update(epoch=1, hist=last["hist"][:1])
    torch.save(last, out / "joint_stgcn_last.ckpt")
    args[args.index("--resume") + 1] = "auto"
    assert ap.main(args) == 0
    assert [r["epoch"] for r in json.loads((out / "history.json").read_text())] == [1, 2]
    assert "resume] from" in (out / "asl_pretrain.log").read_text(encoding="utf-8")
    # loads like the INCLUDE checkpoints: strict head swap to the 100 PSL classes
    _, info = oh.load_pretrained(STGCN_DIR / "include/st_gcn/config.yaml", out / "joint_stgcn/joint_stgcn.ckpt",
                                 num_class=100)
    assert info["missing"] == ["decoder.classifier.bias", "decoder.classifier.weight"]


@needs_model
def test_subset_run_records_the_subset(tmp_path):
    gis = _fake_gislr_prep(tmp_path / "gis", n_signers=5, per=4)
    ap = _load("asl_pretrain")
    out = tmp_path / "small"
    args = _args([gis], out, "--subset-signers", "2", "--subset-per-class", "3", "--ckpt-name", "asl_small_stgcn")
    args[args.index("--epochs") + 1] = "1"
    assert ap.main(args) == 0
    rep = json.loads((out / "data_report.json").read_text())
    assert rep["split"]["n_train"] == 5 * 3 and len(rep["split"]["subset"]["signers"]) == 2
    assert (out / "asl_stgcn_small_last.ckpt").exists() is False and (out / "asl_small_stgcn_last.ckpt").exists()


def test_joint_loss_is_one_softmax_per_head():
    """The masked per-head loss used for J equals the mean of separate cross-entropies on the heads' columns."""
    logits = torch.randn(6, 9)
    y = torch.tensor([0, 4, 2, 5, 8, 6])          # heads [0, 5) and [5, 9)
    F = torch.nn.functional
    ref = (F.cross_entropy(logits[:3, :5], y[:3], label_smoothing=0.1, reduction="sum")
           + F.cross_entropy(logits[3:, 5:], y[3:] - 5, label_smoothing=0.1, reduction="sum")) / 6
    tot = sum(F.cross_entropy(logits[m, lo:hi], y[m] - lo, label_smoothing=0.1, reduction="sum")
              for lo, hi in ((0, 5), (5, 9)) for m in [(y >= lo) & (y < hi)])
    assert torch.allclose(tot / 6, ref)
    src = (ROOT / "scripts/asl_pretrain.py").read_text(encoding="utf-8")
    assert "logits[m, s_[\"lo\"]:s_[\"hi\"]], yb[m] - s_[\"lo\"]" in src


# ---------------------------------------------------------------------------------------------
# configs
# ---------------------------------------------------------------------------------------------

def _yaml(name):
    return yaml.safe_load((ROOT / "configs/experiments" / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("stage", ["pilot", "grid"])
def test_joint_configs_equal_m5_except_conditions(stage):
    j, m5 = _yaml(f"m6_joint_{stage}.yaml"), _yaml(f"m5_{stage}.yaml")
    for k in set(j) | set(m5):
        if k in ("name", "conditions", "shots"):   # m6a / m6j grids list shots per condition: [1, 2]
            continue
        if k == "paths":
            assert {**j[k], "out_dir": None} == {**m5[k], "out_dir": None}
        else:
            assert j[k] == m5[k], k
    c5 = m5["conditions"]["include_dpc_C"]
    for name in ("joint_stgcn_C", "joint_noaug_stgcn_C"):
        c = j["conditions"][name]
        assert c["train"] == c5["train"] and c["head_init"] == "zero" and c["kind"] == "openhands"
        assert c["ckpt"] == f"{name[:-2]}/{name[:-2]}.ckpt"


def test_ctrl_grid_is_the_m3_protocol():
    g, m3, m4 = _yaml("m6_ctrl_grid.yaml"), _yaml("m3_grid.yaml"), _yaml("m4_grid.yaml")
    assert g["loader"] == m3["loader"] == m4["loader"] and g["data"] == m3["data"] and g["eval"] == m3["eval"]
    same = {k: v for k, v in g["train"].items() if k not in ("epochs", "log_every", "save_checkpoint")}
    assert same == {k: v for k, v in m3["train"].items() if k not in ("epochs", "log_every")}
    assert g["train"]["epochs"] == 200 and g["train"]["save_checkpoint"] is True
    assert g["shots"] == [1, 2] and g["seeds"] == [0, 1, 2]
    assert g["conditions"]["include_stgcn"] == m3["conditions"]["include_stgcn"]
    for name in ("isl_stgcn", "asl_small_stgcn"):
        assert g["conditions"][name] == {**m4["conditions"]["asl_stgcn"], "ckpt": f"{name}/{name}.ckpt"}


# ---------------------------------------------------------------------------------------------
# Kaggle wrapper
# ---------------------------------------------------------------------------------------------

def _render(tmp_path, steps, hard_stop_h=1.0):
    K = _load("m6_kaggle_kernels")
    code = K.WRAPPER.format(title="t-kernel", slug="t-kernel", steps=steps, summaries=[str(tmp_path / "w/*.md")],
                            code_slug="code-ds", gpu=False, hard_stop_h=hard_stop_h)
    code = code.replace('"/kaggle/working"', repr(str(tmp_path / "w"))).replace("/kaggle/input/", (tmp_path / "in").as_posix() + "/")
    code = code.replace('urllib.request.urlopen("https://github.com", timeout=30)', "pass")
    code = code.replace("time.sleep(120)", "time.sleep(0.5)").replace("time.sleep(5)", "time.sleep(0.2)")
    (tmp_path / "w").mkdir()
    (tmp_path / "in/code-ds/scripts").mkdir(parents=True)
    (tmp_path / "in/code-ds/scripts/asl_pretrain.py").write_text("")
    (tmp_path / "in/code-ds/scripts/ok.py").write_text("import sys\nprint('hello', sys.argv[1:])\n")
    (tmp_path / "in/code-ds/scripts/slow.py").write_text("import time\nprint('start', flush=True)\ntime.sleep(60)\n")
    (tmp_path / "in/code-ds/scripts/bad.py").write_text("raise SystemExit(2)\n")
    p = tmp_path / "kernel.py"
    p.write_text(code, encoding="utf-8")
    return p


def test_wrapper_runs_steps_skips_dependants_and_hard_stops(tmp_path):
    steps = [{"name": "a", "script": "scripts/ok.py", "args": ["--hard-stop-h", "{HS}"], "reserve_h": 0.001, "min_h": 0},
             {"name": "b", "script": "scripts/bad.py", "args": [], "min_h": 0},
             {"name": "c", "script": "scripts/ok.py", "args": [], "needs": ["b"], "min_h": 0},
             {"name": "d", "script": "scripts/slow.py", "args": [], "min_h": 0.0}]
    p = _render(tmp_path, steps, hard_stop_h=0.004)   # 14 s: step d is terminated at the hard stop
    r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=120)
    log = r.stdout
    assert r.returncode == 1
    assert "hello ['--hard-stop-h', '" in log and "{HS}" not in log.split("hello")[1].split("\n")[0]
    assert "[step 3] c: SKIPPED (needs ['b']" in log
    assert "HARD STOP reached" in log
    prog = json.loads((tmp_path / "w/m6_progress.json").read_text())
    assert prog["exit_codes"]["a"] == 0 and prog["exit_codes"]["b"] == 2 and prog["exit_codes"]["c"] is None
    assert (tmp_path / "w/t-kernel_console.log").read_text(encoding="utf-8").count("hello") == 1


def test_kernel_folders_are_written_and_parse(tmp_path):
    K = _load("m6_kaggle_kernels")
    K.main(["--user", "someone", "--gislr-prep-kernel", "other/rumooz-m4-asl-prep", "--out", str(tmp_path),
            "--resume-kernel", "rumooz-m6-joint=someone/rumooz-m6-joint"])
    m = json.loads((tmp_path / "kernel_m6_joint/kernel-metadata.json").read_text())
    assert m["is_private"] and m["enable_gpu"] and m["kernel_type"] == "script"
    assert m["kernel_sources"] == ["other/rumooz-m4-asl-prep", "someone/rumooz-m6-joint"]
    assert "someone/rumooz-include-prep" in m["dataset_sources"]
    src = (tmp_path / "kernel_m6_ctrl/rumooz_m6_ctrl.py").read_text()
    assert "'--subset-signers', '7', '--subset-per-class', '14'" in src
    assert "'auto-include'" in (tmp_path / "kernel_m6_isl/rumooz_m6_isl.py").read_text()
    assert not json.loads((tmp_path / "kernel_m6_gislr_prep/kernel-metadata.json").read_text())["enable_gpu"]
    pre = _load("asl_pretrain")
    assert json.loads((tmp_path / "kernel_m6_ctrl/kernel-metadata.json").read_text())["kernel_sources"] ==         ["other/rumooz-m4-asl-prep", "someone/rumooz-m6-isl"]
    for step in K.joint_steps("joint_stgcn", "joint_stgcn_C", K.JOINT_REG, 6.5)[:1] + K.ctrl_steps(2.5)[:1] + K.isl_steps(2):
        args = [a.replace("{HS}", "9") for a in step["args"]]
        assert "--hard-stop-h" in args and "--require-gpu" in args and "--resume" in args
        ns = pre.argparse.ArgumentParser  # the flags exist in asl_pretrain.py
        text = (ROOT / "scripts/asl_pretrain.py").read_text(encoding="utf-8")
        assert all(f'"{a}"' in text for a in args if a.startswith("--")), (ns, args)
