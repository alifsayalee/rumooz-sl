"""GISLR (Kaggle asl-signs) converter: type/landmark_index mapping, NaN handling, frames, mirroring, splits,
and the pretraining checkpoint format (loads like the INCLUDE checkpoints, strict head swap)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from rumooz_ml import asl_data as asl
from rumooz_ml.landmarks import LHAND, N_LANDMARKS, POSE_MIRROR_PAIRS, RHAND

ROOT = Path(__file__).resolve().parents[1]
FRAMES = [10, 11, 13]  # a gap in the frame numbering (frame 12 missing)
ORDER = [("face", 468), ("left_hand", 21), ("pose", 33), ("right_hand", 21)]  # GISLR row order


def value(frame: int, typ: str, i: int, axis: int) -> float:
    """Unique, recognisable coordinate per (frame, type, index, axis)."""
    code = {"face": 1, "left_hand": 2, "pose": 3, "right_hand": 4}[typ]
    return round(0.1 * axis + code * 0.01 + i * 1e-4 + (frame - 10) * 1e-6, 7)


def synthetic_frame_table():
    rows = []
    for f in FRAMES:
        for typ, n in ORDER:
            for i in range(n):
                missing = (typ == "right_hand" and f == 11) or (typ == "left_hand" and f == 13)
                x, y, z = (np.nan, np.nan, np.nan) if missing else (value(f, typ, i, 0), value(f, typ, i, 1),
                                                                     value(f, typ, i, 2))
                rows.append((f, f"{f}-{typ}-{i}", typ, i, x, y, z))
    return rows


@pytest.fixture
def parquet_file(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = synthetic_frame_table()
    cols = list(zip(*rows))
    tab = pa.table({"frame": pa.array(cols[0], pa.int16()), "row_id": pa.array(cols[1]),
                    "type": pa.array(cols[2]), "landmark_index": pa.array(cols[3], pa.int16()),
                    "x": pa.array(cols[4], pa.float64()), "y": pa.array(cols[5], pa.float64()),
                    "z": pa.array(cols[6], pa.float64())})
    p = tmp_path / "train_landmark_files" / "123" / "456.parquet"
    p.parent.mkdir(parents=True)
    pq.write_table(tab, p)
    return p


@pytest.mark.parametrize("with_face", [True, False])
def test_mapping_by_type_and_index(parquet_file, with_face):
    lm, frames = asl.read_parquet(parquet_file, with_face=with_face)
    assert lm.shape == (3, N_LANDMARKS, 3) and lm.dtype == np.float32
    assert frames.tolist() == FRAMES
    for t, f in enumerate(FRAMES):
        for i in (0, 11, 12, 32):  # pose -> rows 0..32 (nose, shoulders, last)
            assert lm[t, i, 0] == pytest.approx(value(f, "pose", i, 0), abs=1e-6)
            assert lm[t, i, 1] == pytest.approx(value(f, "pose", i, 1), abs=1e-6)
            assert lm[t, i, 2] == pytest.approx(value(f, "pose", i, 2), abs=1e-6)
        if f != 13:
            for i in (0, 20):  # left_hand -> rows 33..53
                assert lm[t, 33 + i, 0] == pytest.approx(value(f, "left_hand", i, 0), abs=1e-6)
        if f != 11:
            for i in (0, 20):  # right_hand -> rows 54..74
                assert lm[t, 54 + i, 1] == pytest.approx(value(f, "right_hand", i, 1), abs=1e-6)
        face = lm[t, 75:]
        if with_face:  # face -> rows 75..542
            assert face[0, 0] == pytest.approx(value(f, "face", 0, 0), abs=1e-6)
            assert face[467, 2] == pytest.approx(value(f, "face", 467, 2), abs=1e-6)
        else:
            assert np.isnan(face).all()
    # NaN stays NaN (missing hands), never 0
    assert np.isnan(lm[1, RHAND]).all() and np.isnan(lm[2, LHAND]).all()
    assert np.isfinite(lm[:, :33]).all()


def test_gislr_to_lm_rejects_bad_input():
    with pytest.raises(asl.GislrFormatError, match="unknown"):
        asl.gislr_to_lm([0], ["lips"], [0], [0.1], [0.1], [0.0])
    with pytest.raises(asl.GislrFormatError, match="out of range"):
        asl.gislr_to_lm([0], ["left_hand"], [21], [0.1], [0.1], [0.0])
    with pytest.raises(asl.GislrFormatError, match="duplicated"):
        asl.gislr_to_lm([0, 0], ["pose", "pose"], [3, 3], [0.1, 0.2], [0.1, 0.2], [0.0, 0.0])


def test_row_order_does_not_matter():
    rows = synthetic_frame_table()
    perm = np.random.default_rng(0).permutation(len(rows))
    shuffled = [rows[i] for i in perm]
    a, fa = asl.gislr_to_lm(*[list(c) for c in zip(*rows)][:1], *[list(c) for c in zip(*rows)][2:])
    b, fb = asl.gislr_to_lm(*[list(c) for c in zip(*shuffled)][:1], *[list(c) for c in zip(*shuffled)][2:])
    assert np.array_equal(fa, fb)
    np.testing.assert_array_equal(a, b)


def test_frames_to_ms_keeps_gaps():
    np.testing.assert_allclose(asl.frames_to_ms(np.array(FRAMES), fps=30.0), [0.0, 1000 / 30, 3000 / 30])


def test_mirror_lm_swaps_and_is_an_involution(parquet_file):
    lm, _ = asl.read_parquet(parquet_file, with_face=True)
    m = asl.mirror_lm(lm)
    np.testing.assert_allclose(asl.mirror_lm(m), lm, atol=1e-6)
    # hands swapped and x flipped
    np.testing.assert_allclose(m[0, LHAND, 0], 1 - lm[0, RHAND, 0], atol=1e-6)
    np.testing.assert_allclose(m[0, RHAND, 1], lm[0, LHAND, 1], atol=1e-6)
    # pose pairs swapped (shoulders 11 <-> 12), nose (0) only flipped
    assert (11, 12) in POSE_MIRROR_PAIRS
    assert m[0, 11, 1] == pytest.approx(lm[0, 12, 1])
    assert m[0, 0, 0] == pytest.approx(1 - lm[0, 0, 0])
    assert np.isnan(m[1, LHAND]).all()  # frame 11: right hand missing -> mirrored left missing


def test_prepare_sequence_shape(parquet_file):
    pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from rumooz_ml import dataset as ds, openhands_compat as oh

    if not oh.OPENHANDS_DIR.exists():
        pytest.skip("third_party/OpenHands not cloned")
    cfg = ds.LoaderConfig(missing_xy=(-3.78, -2.94))
    x, st = asl.prepare_sequence(parquet_file, cfg=cfg)
    # 3 frames over 0.1 s at 30 fps -> 25 fps grid: floor(0.1 * 25) + 1 = 3 frames
    assert tuple(x.shape) == (2, 3, 27)
    import torch

    assert torch.isfinite(x).all()


def test_signer_split_is_signer_independent():
    rows = [{"participant_id": str(p), "sign": "a"} for p in range(21) for _ in range(5)]
    tr, va, vs = asl.signer_split(rows, 3, seed=0)
    assert len(vs) == 3 and len(va) == 15 and len(tr) == 90
    assert not ({r["participant_id"] for r in tr} & {r["participant_id"] for r in va})
    assert asl.signer_split(rows, 3, seed=0)[2] == vs
    with pytest.raises(ValueError):
        asl.signer_split(rows, 21)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pretrain_checkpoint_loads_with_strict_head_swap(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from rumooz_ml import openhands_compat as oh

    cfg = ROOT / "models/openhands/include_stgcn/include/st_gcn/config.yaml"
    if not cfg.exists() or not oh.OPENHANDS_DIR.exists():
        pytest.skip("include_stgcn config / OpenHands not available")
    ap = _load_script("asl_pretrain")
    model = oh.build_model(cfg, 250)
    ck = tmp_path / "asl_stgcn.ckpt"
    ap.save_checkpoint(ck, model, {"classes": [f"s{i}" for i in range(250)], "epoch": 1})
    m, info = oh.load_pretrained(cfg, ck, num_class=100)
    assert info["missing"] == ["decoder.classifier.bias", "decoder.classifier.weight"]
    assert info["ckpt_classes"] == 250
    sd_new, sd_old = m.state_dict(), model.state_dict()
    for k, v in sd_old.items():
        if not k.startswith("decoder.classifier."):
            assert (sd_new[k] == v).all(), k
    m250, info250 = oh.load_pretrained(cfg, ck)
    assert info250["missing"] == []


def test_find_gislr_root(tmp_path):
    ap = _load_script("asl_prep")
    d = tmp_path / "datasets" / "someone" / "mirror" / "asl-signs"
    (d / "train_landmark_files" / "1").mkdir(parents=True)
    (d / "train.csv").write_text("path,participant_id,sequence_id,sign\n")
    assert ap.find_gislr_root(tmp_path) == d


def test_bucket_batch_sampler_covers_and_groups_lengths():
    ap = _load_script("asl_pretrain")
    lengths = np.random.default_rng(1).integers(4, 200, size=1000)
    s = ap.BucketBatchSampler(lengths, batch_size=16, seed=0, pool_batches=10)
    batches = list(s)
    assert len(batches) == len(s) == 6 * 10 + 40 // 16  # 6 full pools of 160 + a pool of 40
    flat = [i for b in batches for i in b]
    assert len(flat) == len(set(flat)) and all(len(b) == 16 for b in batches)
    spread = np.mean([lengths[b].max() - lengths[b].min() for b in batches])
    assert spread < 40  # random batches of 16 from U(4, 200) spread ~170
    assert list(s) != batches  # a new order every epoch


def test_prep_chunks_and_prepared_loading_with_per_signer_mirroring(tmp_path, parquet_file):
    """asl_prep.py writes chunks (as recorded + mirrored); asl_pretrain.load_prepared picks the mirrored version
    for signers whose sequences are mostly left-dominant."""
    pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from rumooz_ml import openhands_compat as oh

    if not oh.OPENHANDS_DIR.exists():
        pytest.skip("third_party/OpenHands not cloned")
    import shutil

    root = parquet_file.parents[2]  # .../<tmp>/ holding train_landmark_files/123/456.parquet
    lines = ["path,participant_id,sequence_id,sign"]
    # synthetic sequence: left hand missing in frame 13, right hand in frame 11 -> 2 left / 2 right frames: a tie;
    # make signer 7 left-dominant by dropping the right hand everywhere in its copy
    import pyarrow.parquet as pq

    tab = pq.read_table(parquet_file).to_pandas()
    left_only = tab.copy()
    left_only.loc[left_only["type"] == "right_hand", ["x", "y", "z"]] = np.nan
    for pid, df in (("7", left_only), ("8", tab)):
        for k in range(3):
            f = root / "train_landmark_files" / pid / f"{k}.parquet"
            f.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(f)
            lines.append(f"train_landmark_files/{pid}/{k}.parquet,{pid},{k},sign{k}")
    shutil.rmtree(root / "train_landmark_files" / "123")
    (root / "train.csv").write_text("\n".join(lines) + "\n")
    prep = _load_script("asl_prep")
    out = tmp_path / "prep"
    assert prep.main(["--data-root", str(root), "--out", str(out), "--chunk-size", "4", "--workers", "0",
                      "--read-path", "columns", "--max-missing", "0"]) == 0
    assert sorted(p.name for p in out.glob("asl_prep_chunk_*.npz")) == ["asl_prep_chunk_000.npz", "asl_prep_chunk_001.npz"]
    ap = _load_script("asl_pretrain")
    xs, ys, pids, classes, rep = ap.load_prepared(out, "signer")
    assert len(xs) == 6 and classes == ["sign0", "sign1", "sign2"] and ys == [0, 1, 2, 0, 1, 2]
    assert rep["signers"]["7"]["mirrored"] and not rep["signers"]["8"]["mirrored"]
    xs_none, *_ = ap.load_prepared(out, "none")
    assert xs[3].shape == (2, 3, 27) and np.allclose(xs[3], xs_none[3])            # signer 8 unchanged
    assert not np.allclose(xs[0], xs_none[0])                                       # signer 7 mirrored
    assert np.allclose(xs[0][0, :, 0], -xs_none[0][0, :, 0], atol=1e-2)             # nose x flipped about the centre
