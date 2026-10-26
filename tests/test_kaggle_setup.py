"""Kaggle runtime setup (rumooz_ml/kaggle_setup.py), the landmark parts packaging
(scripts/package_for_kaggle.py) and scripts/kaggle_train.py wiring, against a simulated /kaggle/input.
Synthetic data only; no network (checkpoints come from file:// URLs); the real-data end-to-end run is
scripts/kaggle_simulate.py."""
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from rumooz_ml import kaggle_setup as ks  # noqa: E402
import kaggle_simulate as sim  # noqa: E402
import package_for_kaggle as pk  # noqa: E402


# ---------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------

def make_tree(root: Path, n_hfad=12, n_dict=14, size=3000, seed=0) -> Path:
    """A fake landmarks folder with the real root structure (incompressible payloads, so sizes are predictable)."""
    rng = np.random.default_rng(seed)
    for i in range(n_hfad):
        f = root / "hfad" / f"pk-hfad-1_{i}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(rng.bytes(size + 37 * i))
    for i in range(n_dict):
        f = root / "psl_dictionary" / f"{i % 3}-cat" / f"{8000 + i}-w{i}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(rng.bytes(size + 91 * i))
    (root / "manifests").mkdir(exist_ok=True)
    (root / "manifests" / "hfad_index.csv").write_text("gloss,path\n1,raw/x.mp4\n", encoding="utf-8")
    (root / "extract_log.csv").write_text("file,ok\na,1\n", encoding="utf-8")
    return root


def tree_files(root: Path) -> dict[str, str]:
    skip = {ks.MANIFEST_NAME, ks.VERIFIED_MARK, "dataset-metadata.json"}
    return {f.relative_to(root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(root.rglob("*")) if f.is_file() and f.name not in skip}


@pytest.fixture()
def parts(tmp_path):
    """(source tree, folder of landmark part zips, code zip). Small limit, so there are several parts."""
    src = make_tree(tmp_path / "src")
    pdir = tmp_path / "parts"
    out = pk.write_parts(src, pdir, limit=30_000, target=26_000)
    assert len(out) >= 3
    code = tmp_path / "code_src"
    (code / "rumooz_ml").mkdir(parents=True)
    (code / "rumooz_ml" / "__init__.py").write_text("")
    (code / "scripts").mkdir()
    cz = tmp_path / "rumooz-code.zip"
    with zipfile.ZipFile(cz, "w") as z:
        z.write(code / "rumooz_ml" / "__init__.py", "rumooz_ml/__init__.py")
        z.writestr("scripts/x.py", "")
    return src, pdir, cz


# ---------------------------------------------------------------------------------------------
# packaging
# ---------------------------------------------------------------------------------------------

def test_plan_parts_fits_target_covers_all_and_reserves_for_manifest():
    sizes = {f"f{i}": 100 + (i * 37) % 400 for i in range(60)}
    plan = pk.plan_parts(sizes, target=1200, first_reserve=300)
    flat = [r for p in plan for r in p]
    assert sorted(flat) == sorted(sizes) and len(flat) == len(set(flat))
    assert sum(sizes[r] for r in plan[0]) <= 1200 - 300
    assert all(sum(sizes[r] for r in p) <= 1200 for p in plan)
    assert plan == pk.plan_parts(sizes, target=1200, first_reserve=300)        # deterministic
    with pytest.raises(ValueError):
        pk.plan_parts({"big": 5000}, target=1200)


def test_face_nan_packaging_preserves_the_first_75_points_exactly(tmp_path):
    from rumooz_ml.dataset import load_npz
    rng = np.random.default_rng(1)
    lm = rng.uniform(0, 1, size=(20, 543, 3)).astype(np.float16)
    lm[3, 10:20] = np.nan                                  # a gap in the kept rows survives as NaN too
    src = tmp_path / "in" / "clip.npz"
    src.parent.mkdir()
    extras = {"t_ms": np.arange(20, dtype=np.float32) * 40, "vis": rng.uniform(0, 1, (20, 543)).astype(np.float16)}
    np.savez_compressed(src, lm=lm, meta=json.dumps({"n_frames": 20, "fps": 25.0}), **extras)
    before = src.read_bytes()
    dst = tmp_path / "out" / "sub" / "clip.npz"
    pk.strip_face_npz(src, dst)
    assert src.read_bytes() == before                      # the original is untouched
    with np.load(dst, allow_pickle=False) as a, np.load(src, allow_pickle=False) as b:
        assert sorted(a.files) == sorted(b.files)
        assert a["lm"].shape == (20, 543, 3) and a["lm"].dtype == np.float16
        assert np.array_equal(a["lm"][:, :75], b["lm"][:, :75], equal_nan=True)
        assert np.isnan(a["lm"][:, 75:]).all()
        for k in set(b.files) - {"lm"}:
            assert np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype
    assert dst.stat().st_size < src.stat().st_size
    assert np.array_equal(load_npz(dst)["lm"][:, :75], load_npz(src)["lm"][:, :75], equal_nan=True)


def test_parts_are_small_share_one_root_and_part01_has_the_manifest(parts):
    src, pdir, _ = parts
    zips = sorted(pdir.glob("rumooz-psl-landmarks.part*.zip"))
    assert [z.name for z in zips] == [f"rumooz-psl-landmarks.part{i:02d}.zip" for i in range(1, len(zips) + 1)]
    assert all(z.stat().st_size < 30_000 for z in zips)
    roots = set()
    members: dict[str, int] = {}
    for i, z in enumerate(zips, 1):
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                roots.add(n.split("/")[0])
                assert n not in members                    # a file lives in exactly one part
                members[n] = i
    assert roots <= set(ks.PART_ENTRIES) and {"hfad", "psl_dictionary", "manifests"} <= roots
    assert members[ks.MANIFEST_NAME] == 1
    man = json.loads(zipfile.ZipFile(zips[0]).read(ks.MANIFEST_NAME))
    assert man["n_files"] == len(man["files"]) == len(tree_files(src)) == len(members) - 1
    assert man["n_parts"] == len(zips)
    for f in man["files"]:
        assert members[f["path"]] == f["part"]
        assert f["sha256"] == tree_files(src)[f["path"]]
        assert f["size"] == (src / f["path"]).stat().st_size


# ---------------------------------------------------------------------------------------------
# landmarks: both Kaggle layouts, then the failure modes
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("layout", ["unpacked", "zipped", "mixed", "flat"])
def test_merge_from_either_layout_reproduces_the_tree(tmp_path, parts, layout):
    src, pdir, cz = parts
    inp = sim.build_input(tmp_path / "input", layout, pdir, cz)
    srcs = ks.find_landmark_sources(inp)
    # code zip / code folder are not sources; a flat layout is one merged root
    assert len(srcs) == (1 if layout == "flat" else len(list(pdir.glob("*.zip"))))
    dest = ks.prepare_landmarks(inp, tmp_path / "scratch" / "landmarks", log=lambda m: None)
    assert tree_files(dest) == tree_files(src)
    assert ks.verify_landmarks(dest) == []
    # a second call reuses the verified merge
    msgs = []
    assert ks.prepare_landmarks(inp, dest, log=msgs.append) == dest and "already merged" in msgs[0]


def test_kaggle_nesting_one_more_folder_level_and_duplicates(tmp_path, parts):
    src, pdir, cz = parts
    inp = sim.build_input(tmp_path / "input", "unpacked", pdir, cz)
    # nested <owner>/<slug>/<zip name>/ plus the same dataset attached a second time as zips
    inner = inp / "rumooz-psl-landmarks"
    nest = inp / "datasets" / "alifsayali" / "rumooz-psl-landmarks"
    nest.parent.mkdir(parents=True)
    inner.rename(nest)
    dup = inp / "again"
    dup.mkdir()
    for z in pdir.glob("*.zip"):
        (dup / z.name).write_bytes(z.read_bytes())
    dest = ks.prepare_landmarks(inp, tmp_path / "lm", log=lambda m: None)
    assert tree_files(dest) == tree_files(src)


def test_missing_part_stops_with_a_clear_error_naming_the_part(tmp_path, parts):
    src, pdir, cz = parts
    inp = sim.build_input(tmp_path / "input", "zipped", pdir, cz)
    victim = sorted((inp / "rumooz-psl-landmarks").glob("*.part02.zip"))[0]
    victim.unlink()
    with pytest.raises(ks.SetupError) as e:
        ks.prepare_landmarks(inp, tmp_path / "lm", log=lambda m: None)
    msg = str(e.value)
    assert "FAILED" in msg and "missing" in msg and "part(s) 02" in msg


def test_missing_part01_means_no_manifest(tmp_path, parts):
    _, pdir, cz = parts
    inp = sim.build_input(tmp_path / "input", "unpacked", pdir, cz)
    shutil.rmtree(inp / "rumooz-psl-landmarks" / "rumooz-psl-landmarks.part01")
    with pytest.raises(ks.SetupError, match="parts_manifest.json not found"):
        ks.prepare_landmarks(inp, tmp_path / "lm", log=lambda m: None)


def test_corrupt_file_fails_the_sha256_check(tmp_path, parts):
    _, pdir, cz = parts
    inp = sim.build_input(tmp_path / "input", "unpacked", pdir, cz)
    f = next((inp / "rumooz-psl-landmarks").glob("*.part03/hfad/*.npz"), None) or \
        next((inp / "rumooz-psl-landmarks").glob("*.part03/psl_dictionary/*/*.npz"))
    data = bytearray(f.read_bytes())
    data[10] ^= 0xFF                                               # same size, different content
    f.write_bytes(bytes(data))
    with pytest.raises(ks.SetupError, match="wrong size or sha256"):
        ks.prepare_landmarks(inp, tmp_path / "lm", log=lambda m: None)


def test_extra_landmark_file_fails_the_count_check(tmp_path, parts):
    _, pdir, cz = parts
    inp = sim.build_input(tmp_path / "input", "unpacked", pdir, cz)
    stray = inp / "rumooz-psl-landmarks" / "rumooz-psl-landmarks.part01" / "hfad" / "stray.npz"
    stray.parent.mkdir(exist_ok=True)
    stray.write_bytes(b"x")
    with pytest.raises(ks.SetupError, match="not in the manifest"):
        ks.prepare_landmarks(inp, tmp_path / "lm", log=lambda m: None)


def test_nothing_attached(tmp_path):
    (tmp_path / "input").mkdir()
    with pytest.raises(ks.SetupError, match="no landmark files"):
        ks.prepare_landmarks(tmp_path / "input", tmp_path / "lm", log=lambda m: None)


def test_zip_slip_is_refused(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with zipfile.ZipFile(z) as zf, pytest.raises(ks.SetupError, match="unsafe"):
        ks.safe_extract(zf, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_find_code_root_unpacked_and_zip(tmp_path, parts):
    _, pdir, cz = parts
    inp = sim.build_input(tmp_path / "unpacked", "unpacked", pdir, cz)
    assert ks.find_code_root(inp, tmp_path / "s1") == inp / "rumooz-code"
    only_zip = tmp_path / "zonly"
    only_zip.mkdir()
    (only_zip / cz.name).write_bytes(cz.read_bytes())
    got = ks.find_code_root(only_zip, tmp_path / "s2")
    assert (got / "rumooz_ml" / "__init__.py").exists() and got.parent == tmp_path / "s2"
    with pytest.raises(ks.SetupError):
        ks.find_code_root(tmp_path / "parts", tmp_path / "s3")


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("RUMOOZ_KAGGLE_INPUT", str(tmp_path / "in"))
    monkeypatch.setenv("RUMOOZ_KAGGLE_WORKING", str(tmp_path / "wk"))
    monkeypatch.setenv("RUMOOZ_KAGGLE_TMP", str(tmp_path / "tmp"))
    assert ks.kaggle_input_root() == tmp_path / "in"
    assert ks.kaggle_working_root() == tmp_path / "wk"
    assert ks.scratch_root() == tmp_path / "tmp" and (tmp_path / "tmp").is_dir()
    assert ks.kaggle_input_root("/x") == Path("/x")                   # explicit beats env


# ---------------------------------------------------------------------------------------------
# checkpoints: download + verify + unzip, from a file:// "release"
# ---------------------------------------------------------------------------------------------

def make_release(folder: Path) -> tuple[dict[str, str], dict[str, bytes]]:
    """Tiny stand-ins for the release zips with the real internal layouts. Returns (sha256 by name, payloads)."""
    folder.mkdir(parents=True)
    layouts = {"include_stgcn": ["include/st_gcn/config.yaml", "include/st_gcn/epoch=215-step=23543.ckpt"],
               "include_slgcn": ["include/sl_gcn/config.yaml", "include/sl_gcn/epoch=112-step=12203.ckpt"],
               "include_dpc": ["epoch=153-step=8315.ckpt"], "raw_dpc": ["epoch=499-step=308499.ckpt"],
               "include_metadata": ["Train_Test_Split/test_include.csv"]}
    shas, payload = {}, {}
    for name, files in layouts.items():
        z = folder / f"{name}.zip"
        with zipfile.ZipFile(z, "w") as zf:
            for f in files:
                zf.writestr(f, f"{name}:{f}")
                payload[f"{name}/{f}"] = f"{name}:{f}".encode()
        shas[name] = hashlib.sha256(z.read_bytes()).hexdigest()
    return shas, payload


def test_checkpoints_download_verify_unzip_with_local_layout(tmp_path):
    shas, payload = make_release(tmp_path / "release")
    url = (tmp_path / "release").as_uri()
    logs = []
    root = ks.prepare_checkpoints(tmp_path / "models" / "openhands", base_url=url, sha256=shas,
                                  backoff_s=0, log=logs.append)
    for rel, data in payload.items():
        assert (root / rel).read_bytes() == data
    assert not list((tmp_path / "models").glob("checkpoint_zips/*.zip"))   # downloaded zips are removed
    # resumable: with the release gone, everything is already prepared
    for z in (tmp_path / "release").glob("*.zip"):
        z.unlink()
    logs.clear()
    ks.prepare_checkpoints(root, base_url=url, sha256=shas, backoff_s=0, log=logs.append)
    assert all("already prepared" in m for m in logs) and len(logs) == 5


def test_checkpoint_sha_mismatch_is_refused_and_leaves_nothing(tmp_path):
    shas, _ = make_release(tmp_path / "release")
    bad = dict(shas, include_stgcn="0" * 64)
    with pytest.raises(ks.SetupError, match="include_stgcn"):
        ks.prepare_checkpoints(tmp_path / "m", names=["include_stgcn"], base_url=(tmp_path / "release").as_uri(),
                               sha256=bad, retries=2, backoff_s=0, log=lambda m: None)
    assert not (tmp_path / "m" / "include_stgcn").exists()


def test_attached_dataset_is_the_fallback_when_the_download_fails(tmp_path):
    shas, _ = make_release(tmp_path / "release")
    att = tmp_path / "input" / "openhands-checkpoints"
    (att / "include_stgcn" / "include" / "st_gcn").mkdir(parents=True)
    (att / "include_stgcn" / "include" / "st_gcn" / "config.yaml").write_text("from attached")
    assert ks.find_attached_checkpoints(tmp_path / "input") == [att]
    msgs = []
    root = ks.prepare_checkpoints(tmp_path / "m", names=["include_stgcn"], base_url=(tmp_path / "nowhere").as_uri(),
                                  sha256=shas, attached_roots=[att], retries=1, backoff_s=0, log=msgs.append)
    assert (root / "include_stgcn" / "include" / "st_gcn" / "config.yaml").read_text() == "from attached"
    assert any("attached copy" in m for m in msgs)
    with pytest.raises(ks.SetupError, match="Internet ON"):          # no attached dataset: clear message
        ks.prepare_checkpoints(tmp_path / "m2", names=["include_stgcn"], base_url=(tmp_path / "nowhere").as_uri(),
                               sha256=shas, retries=1, backoff_s=0, log=lambda m: None)


def test_shared_checkpoint_config_matches_the_experiment_configs():
    import yaml
    cfg = ks.load_checkpoint_cfg()
    assert set(cfg["sha256"]) == {"include_stgcn", "include_slgcn", "include_dpc", "raw_dpc", "include_metadata"}
    assert all(len(v) == 64 for v in cfg["sha256"].values())
    assert cfg["base_url"].startswith("https://github.com/AI4Bharat/OpenHands/releases/download/")
    for f in (REPO / "configs" / "experiments").glob("*.yaml"):
        for name, c in (yaml.safe_load(f.read_text(encoding="utf-8")).get("conditions") or {}).items():
            for key in ("config", "ckpt"):
                if c.get(key):
                    # OpenHands release checkpoints, or our own (installed by install_own_checkpoint)
                    assert c[key].split("/")[0] in set(cfg["sha256"]) | ks.OWN_CHECKPOINTS,                         f"{f.name}:{name}:{key} = {c[key]}"
    ps1 = (REPO / "scripts" / "setup_env.ps1").read_text(encoding="utf-8")
    assert "openhands_checkpoints.json" in ps1                       # setup_env.ps1 reads the same file


# ---------------------------------------------------------------------------------------------
# scripts/kaggle_train.py wiring, with a stub pipeline instead of a training run
# ---------------------------------------------------------------------------------------------

def stub_code(root: Path) -> Path:
    (root / "rumooz_ml").mkdir(parents=True)
    (root / "rumooz_ml" / "__init__.py").write_text("")
    (root / "scripts").mkdir()
    (root / "scripts" / "kaggle_pipeline.py").write_text(
        "import sys, json, os\n"
        "p = sys.argv[sys.argv.index('--out') + 1] + '_args.json'\n"
        "os.makedirs(os.path.dirname(p), exist_ok=True)\n"
        "json.dump({'argv': sys.argv[1:], 'input': os.environ.get('RUMOOZ_KAGGLE_INPUT')}, open(p, 'w'))\n")
    return root


def run_kaggle_train(tmp_path, parts, extra, layout="zipped", drop_part=None):
    import kaggle_train
    src, pdir, cz = parts
    inp = sim.build_input(tmp_path / "input", layout, pdir, cz)
    if drop_part:
        victim = next((inp / "rumooz-psl-landmarks").glob(f"*part{drop_part}*"))
        shutil.rmtree(victim) if victim.is_dir() else victim.unlink()
    shas, payload = make_release(tmp_path / "release")
    cfg_sha = tmp_path / "sha.json"
    cfg_sha.write_text(json.dumps({"base_url": "x", "sha256": shas}))
    code = stub_code(tmp_path / "code")
    orig = ks.CHECKPOINT_CFG
    ks.CHECKPOINT_CFG = cfg_sha
    try:
        kaggle_train.main(["--input-root", str(inp), "--scratch", str(tmp_path / "scratch"), "--code", str(code),
                           "--out", str(tmp_path / "working" / "results"), "--checkpoint-url",
                           (tmp_path / "release").as_uri(), "--stage", "pilot", "--budgets", "1", *extra])
    finally:
        ks.CHECKPOINT_CFG = orig
    return inp


def test_kaggle_train_runs_the_pipeline_on_the_merged_and_downloaded_inputs(tmp_path, parts):
    pytest.importorskip("torch")
    inp = run_kaggle_train(tmp_path, parts, ["--dry-small"])
    args = json.loads((tmp_path / "working" / "results_args.json").read_text())
    a = args["argv"]
    assert Path(a[a.index("--landmarks") + 1]) == tmp_path / "scratch" / "landmarks"
    assert Path(a[a.index("--checkpoints") + 1]) == tmp_path / "scratch" / "models" / "openhands"
    assert a[a.index("--stage") + 1] == "pilot" and "--dry-small" in a
    assert args["input"] == str(inp)
    assert (tmp_path / "scratch" / "models" / "openhands" / "include_stgcn" / "include" / "st_gcn" / "config.yaml").exists()
    assert not (tmp_path / "working" / "landmarks").exists()          # nothing heavy under the outputs


def test_kaggle_train_stops_with_a_clear_error_when_a_part_is_missing(tmp_path, parts):
    with pytest.raises(SystemExit) as e:
        run_kaggle_train(tmp_path, parts, [], layout="unpacked", drop_part="02")
    assert "ERROR" in str(e.value) and "part(s) 02" in str(e.value)
    assert not (tmp_path / "working" / "results_args.json").exists()  # the pipeline never started


def test_find_selection_default_search_root_comes_from_the_env(tmp_path, monkeypatch):
    from kaggle_pipeline import find_selection
    hit = tmp_path / "input" / "rumooz-pilot-results" / "results" / "m3_selection.json"
    hit.parent.mkdir(parents=True)
    hit.write_text("{}")
    monkeypatch.setenv("RUMOOZ_KAGGLE_INPUT", str(tmp_path / "input"))
    assert find_selection(None, tmp_path / "out") == hit


def test_install_own_checkpoint_finds_kernel_output(tmp_path):
    inp = tmp_path / "input" / "notebooks" / "alifsayali" / "rumooz-m4-asl-pretrain" / "asl_pretrain" / "asl_stgcn"
    inp.mkdir(parents=True)
    (inp / "asl_stgcn.ckpt").write_bytes(b"weights")
    (inp / "config.yaml").write_text("model: {}\n")
    big = tmp_path / "input" / "datasets" / "x" / "train_landmark_files" / "asl_stgcn"
    big.mkdir(parents=True)
    (big / "asl_stgcn.ckpt").write_bytes(b"never looked at")
    models = tmp_path / "models"
    got = ks.install_own_checkpoint(tmp_path / "input", models, "asl_stgcn", log=lambda m: None)
    assert got == models / "asl_stgcn" / "asl_stgcn.ckpt" and got.read_bytes() == b"weights"
    assert (models / "asl_stgcn" / "config.yaml").exists()
    assert ks.install_own_checkpoint(tmp_path / "nothing", models, "other", log=lambda m: None) is None
