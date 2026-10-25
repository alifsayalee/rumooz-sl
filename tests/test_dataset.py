import io
import pickle

import numpy as np
import pytest

from rumooz_ml import dataset as ds, openhands_compat as oh
from rumooz_ml.landmarks import LHAND, RHAND, P

torch = pytest.importorskip("torch")
pytest.importorskip("omegaconf")
needs_oh = pytest.mark.skipif(not oh.OPENHANDS_DIR.exists(), reason="third_party/OpenHands not cloned")


# ---------------------------------------------------------------- interpolation / NaN handling

def test_interpolate_gaps_linear_short_gap_only():
    x = np.arange(12, dtype=np.float32).reshape(12, 1, 1).repeat(2, axis=2)
    x[3:6] = np.nan       # 3-frame internal gap -> filled
    x[8:11] = np.nan      # also 3 frames
    out = ds.interpolate_gaps(x, max_gap=3)
    assert np.allclose(out[:, 0, 0], np.arange(12))
    out2 = ds.interpolate_gaps(x, max_gap=2)  # too long -> stays NaN
    assert np.isnan(out2[3:6]).all() and np.isnan(out2[8:11]).all()


def test_interpolate_gaps_leaves_edges_and_other_columns():
    x = np.ones((10, 3, 2), dtype=np.float32)
    x[:2, 0] = np.nan      # leading gap: no left neighbour
    x[-2:, 0] = np.nan     # trailing gap
    x[4:6, 1] = np.nan     # internal, but column 1 not selected
    out = ds.interpolate_gaps(x, max_gap=5, cols=[0])
    assert np.isnan(out[:2, 0]).all() and np.isnan(out[-2:, 0]).all()
    assert np.isnan(out[4:6, 1]).all()


def test_hand_gap_limit_is_in_seconds_at_any_fps():
    for fps, gap_ok in [(25.0, 7), (119.88, 35)]:   # floor(0.3 s * fps)
        t = 200
        xy = np.random.default_rng(0).uniform(0.3, 0.7, (t, 75, 2)).astype(np.float32)
        xy[50:50 + gap_ok, LHAND] = np.nan
        xy[120:120 + gap_ok + 1, RHAND] = np.nan
        out = ds.interpolate_hand_gaps(xy, fps, 0.3)
        assert np.isfinite(out[:, LHAND]).all(), fps
        assert np.isnan(out[120:120 + gap_ok + 1, RHAND]).all(), fps


def test_interpolation_never_touches_pose_by_default():
    xy = np.full((20, 75, 2), 0.5, dtype=np.float32)
    xy[5:7, :33] = np.nan
    out = ds.interpolate_hand_gaps(xy, 25.0)
    assert np.isnan(out[5:7, :33]).all()


# ---------------------------------------------------------------- aspect

def test_to_canvas_noop_for_16_9():
    xy = np.random.default_rng(1).uniform(0, 1, (5, 75, 2)).astype(np.float32)
    assert np.array_equal(ds.to_canvas(xy, 1280, 720), xy)
    assert np.array_equal(ds.to_canvas(xy, 1920, 1080), xy)


@pytest.mark.parametrize("w,h", [(640, 480), (720, 480), (1080, 1920)])
def test_to_canvas_pillarbox_maps_frame_into_16_9_canvas(w, h):
    xy = np.array([[[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]]], dtype=np.float32)
    out = ds.to_canvas(xy, w, h)
    half = 0.5 * (w / h) / (16 / 9)
    assert np.allclose(out[0, :, 0], [0.5 - half, 0.5 + half, 0.5])
    assert np.allclose(out[0, :, 1], xy[0, :, 1])  # y untouched


def test_to_canvas_preserves_true_geometry():
    """A pixel-space square (100 x 100 px) filmed at 640x480 must have the same normalised
    extent after conversion as the same square filmed at 1280x720 (scaled to equal height)."""
    sq_px = np.array([[0, 0], [100, 0], [0, 100]], dtype=np.float32)
    a = (sq_px + 200) / [640, 480]
    b = (sq_px * 720 / 480 + 300) / [1280, 720]
    ca = ds.to_canvas(a[None], 640, 480)[0]
    cb = ds.to_canvas(b[None], 1280, 720)[0]
    assert np.allclose(ca[1] - ca[0], cb[1] - cb[0], atol=1e-6)
    assert np.allclose(ca[2] - ca[0], cb[2] - cb[0], atol=1e-6)


def test_to_canvas_letterbox_for_wider_frames_and_nan_kept():
    xy = np.array([[[0.5, 0.0], [np.nan, np.nan]]], dtype=np.float32)
    out = ds.to_canvas(xy, 2560, 1080)
    assert out[0, 0, 0] == 0.5 and out[0, 0, 1] > 0.0
    assert np.isnan(out[0, 1]).all()


# ---------------------------------------------------------------- fps

def test_resample_119_88_to_25_fps_linear_motion():
    fps = 119.88
    t = np.arange(240) / fps
    xy = np.stack([t, 2 * t], -1)[:, None, :].repeat(3, axis=1).astype(np.float32)
    out = ds.resample_time(xy, t, 25.0)
    assert len(out) == int(np.floor(t[-1] * 25 + 1e-6)) + 1
    g = np.arange(len(out)) / 25.0
    assert np.allclose(out[:, 0, 0], g, atol=1e-5) and np.allclose(out[:, 0, 1], 2 * g, atol=1e-5)


def test_resample_uses_nearest_when_neighbour_missing():
    t = np.arange(10) / 24.8
    xy = np.arange(10, dtype=np.float32)[:, None, None].repeat(2, axis=2)
    xy[4] = np.nan
    out = ds.resample_time(xy, t, 25.0)
    # values are either a proper blend of two valid frames or copied from the nearest one:
    # never a blend with the missing frame, and at most the frames nearest the gap stay NaN
    assert np.isnan(out[:, 0, 0]).sum() <= 2
    fin = out[np.isfinite(out[:, 0, 0]), 0, 0]
    assert ((fin <= 3.0 + 1e-4) | (fin >= 5.0 - 1e-4)).all()


def test_prepare_clip_same_motion_at_120_and_25_fps_matches():
    def clip(fps, dur=2.0):
        n = int(round(dur * fps))
        tt = np.arange(n) / fps
        lm = np.full((n, 75, 3), np.nan, dtype=np.float32)
        lm[:, :75, 0] = 0.5 + 0.1 * np.sin(np.arange(75))[None]
        lm[:, :75, 1] = 0.5 + 0.1 * np.cos(np.arange(75))[None]
        lm[:, LHAND, 0] += 0.05 * np.sin(2 * np.pi * tt)[:, None]
        lm[:, P["l_shoulder"], :2] = (0.6, 0.4)
        lm[:, P["r_shoulder"], :2] = (0.4, 0.4)
        return lm
    a, _ = ds.prepare_clip(clip(119.88), 119.88, 1920, 1080)
    b, _ = ds.prepare_clip(clip(25.0), 25.0, 1280, 720)
    n = min(a.shape[1], b.shape[1])
    assert abs(a.shape[1] - b.shape[1]) <= 1
    assert torch.allclose(a[:, :n], b[:, :n], atol=2e-3)


def test_t_ms_timestamps_are_used():
    n = 30
    lm = np.random.default_rng(2).uniform(0.3, 0.7, (n, 75, 3)).astype(np.float32)
    t_ms = np.arange(n) * 80.0  # 12.5 fps despite the declared 25
    x, _ = ds.prepare_clip(lm, 25.0, 1280, 720, t_ms=t_ms)
    assert x.shape[1] == round((n - 1) * 0.08 * 25) + 1  # 2.32 s at 25 fps -> 59 frames


# ---------------------------------------------------------------- normalisation vs OpenHands

@needs_oh
def test_prepare_clip_equals_openhands_transform_on_same_input():
    rng = np.random.default_rng(3)
    lm = rng.uniform(0.2, 0.8, (40, 543, 3)).astype(np.float32)
    lm[10:30, LHAND] = np.nan        # long gap: stays missing -> 0 before normalisation
    ours, _ = ds.prepare_clip(lm, 25.0, 1280, 720)
    ref = oh.to_openhands_input(lm)  # OpenHands' PoseSelect + CenterAndScaleNormalize on nan->0
    assert torch.allclose(ours, ref, atol=1e-5)


@needs_oh
def test_normalisation_matches_formula_and_is_finite():
    rng = np.random.default_rng(4)
    lm = rng.uniform(0.2, 0.8, (25, 75, 3)).astype(np.float32)
    lm[3:20, RHAND] = np.nan
    x, _ = ds.prepare_clip(lm, 25.0, 1280, 720, cfg=ds.LoaderConfig(max_gap_s=0.0))
    assert torch.isfinite(x).all()
    pts = np.nan_to_num(lm[:, :75, :2])[:, oh.OPENHANDS_27]
    p1, p2 = pts[:, 3], pts[:, 4]
    centre = ((p1 + p2) / 2).mean(0)
    scale = 1.0 / np.linalg.norm(p1 - p2, axis=1).mean()
    expect = (pts - centre) * scale          # (T, 27, 2)
    assert np.allclose(x.permute(1, 2, 0).numpy(), expect, atol=1e-5)
    # missing right-hand points: OpenHands zeros, centred and scaled like everything else
    assert np.allclose(x[:, 5, 17].numpy(), (-centre * scale), atol=1e-5)


@needs_oh
def test_hfad_4_3_clip_normalises_like_16_9_after_canvas():
    """Same body seen by a 640x480 camera and a 1280x720 camera -> same model input."""
    rng = np.random.default_rng(5)
    body_px = rng.uniform(-150, 150, (20, 75, 2)).astype(np.float32)
    body_px[:, P["l_shoulder"]] = (60, -50)
    body_px[:, P["r_shoulder"]] = (-60, -50)
    a = np.zeros((20, 75, 3), np.float32)
    a[..., :2] = (body_px + [320, 240]) / [640, 480]
    b = np.zeros((20, 75, 3), np.float32)
    b[..., :2] = (body_px * 1.5 + [640, 360]) / [1280, 720]
    xa, _ = ds.prepare_clip(a, 25.0, 640, 480)
    xb, _ = ds.prepare_clip(b, 25.0, 1280, 720)
    assert torch.allclose(xa, xb, atol=1e-4)
    xa_raw, _ = ds.prepare_clip(a, 25.0, 1280, 720)  # forgetting the aspect step changes the input
    assert not torch.allclose(xa_raw, xb, atol=1e-2)


# ---------------------------------------------------------------- examples / shots / io

def _ex(wid, take):
    return ds.Example(str(wid), str(wid), "psl_dictionary", ds.Path(f"{wid}.npz"), 0, 1, take)


def test_select_shots_seeded_and_all():
    pool = [_ex(w, k) for w in range(5) for k in (1, 2)]
    one_a, one_b = ds.select_shots(pool, 1, 0), ds.select_shots(pool, 1, 0)
    assert [(e.word_id, e.take) for e in one_a] == [(e.word_id, e.take) for e in one_b]
    assert len(one_a) == 5 and len({e.word_id for e in one_a}) == 5
    assert len(ds.select_shots(pool, 2, 0)) == 10 and len(ds.select_shots(pool, "all", 0)) == 10
    takes = {tuple(e.take for e in ds.select_shots(pool, 1, s)) for s in range(10)}
    assert len(takes) > 1  # different seeds pick different takes


def test_read_pairs_csv_and_fallback(tmp_path):
    lr = tmp_path / "landmarks"
    (lr / "hfad").mkdir(parents=True)
    (lr / "psl_dictionary" / "1-x").mkdir(parents=True)
    (lr / "hfad" / "pk-hfad-1_red.npz").write_bytes(b"")
    (lr / "psl_dictionary" / "1-x" / "1448-red.npz").write_bytes(b"")
    (lr / "psl_dictionary" / "1-x" / "1-blue.npz").write_bytes(b"")
    rows = ds.read_pairs(tmp_path / "absent.csv", lr)
    assert [(r["word_id"], r["hfad_npz"].name) for r in rows] == [("1448", "pk-hfad-1_red.npz")]
    csvp = tmp_path / "pairs.csv"
    csvp.write_text("word_id,english_label,psl_path,hfad_path\n"
                    "1448,red,data/raw/psl_dictionary/1-x/1448-red.mp4,data/raw/hfad/pk-hfad-1_red.mp4\n")
    rows = ds.read_pairs(csvp, lr)
    assert rows[0]["psl_npz"] == lr / "psl_dictionary" / "1-x" / "1448-red.npz"
    assert rows[0]["hfad_npz"] == lr / "hfad" / "pk-hfad-1_red.npz"


def test_load_npz_optional_keys(tmp_path):
    p = tmp_path / "a.npz"
    np.savez_compressed(p, lm=np.zeros((4, 543, 3), np.float16), meta='{"fps": 25}',
                        t_ms=np.arange(4) * 40.0, vis=np.ones((4, 33), np.float16))
    d = ds.load_npz(p)
    assert d["t_ms"].shape == (4,) and d["vis"].shape == (4, 33) and d["meta"]["fps"] == 25
    np.savez_compressed(p, lm=np.zeros((4, 543, 3), np.float16), meta="{}")
    d = ds.load_npz(p)
    assert d["t_ms"] is None and d["vis"] is None


def test_safe_pickle_loads_arrays_but_blocks_code(tmp_path):
    p = tmp_path / "ok.pkl"
    with open(p, "wb") as f:
        pickle.dump({"keypoints": np.zeros((3, 75, 3)), "confidences": np.zeros((3, 75))}, f)
    assert ds.load_openhands_pickle(p).shape == (3, 75, 3)

    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))
    buf = io.BytesIO()
    pickle.dump({"keypoints": Evil()}, buf)
    buf.seek(0)
    with pytest.raises(pickle.UnpicklingError):
        ds._safe_pickle_load(buf)


# ---------------------------------------------------------------- review additions (M3)

def test_take_difference_flags_a_copied_take():
    rng = np.random.default_rng(7)
    lm = np.full((120, 543, 3), np.nan, np.float32)
    lm[:, :75, :2] = rng.uniform(0.3, 0.7, (120, 75, 2))
    lm[70:110, :75] = lm[10:50, :75] + rng.normal(0, 2e-4, (40, 75, 3)).astype(np.float32)  # re-encoded copy
    assert ds.take_difference(lm, [(10, 49), (70, 109)]) < ds.DUPLICATE_TAKE_TOL
    assert ds.take_difference(lm, [(10, 49), (60, 99)]) > ds.DUPLICATE_TAKE_TOL           # a different stretch
    assert ds.take_difference(lm, [(10, 49)]) == float("inf")


@needs_oh
def test_missing_xy_moves_only_missing_points():
    rng = np.random.default_rng(8)
    lm = rng.uniform(0.2, 0.8, (30, 75, 3)).astype(np.float32)
    lm[5:25, LHAND] = np.nan
    base, _ = ds.prepare_clip(lm, 25.0, 1280, 720)
    fixed, _ = ds.prepare_clip(lm, 25.0, 1280, 720, cfg=ds.LoaderConfig(missing_xy=(-3.0, -2.0)))
    lh_nodes = [i for i, j in enumerate(oh.OPENHANDS_27) if 33 <= j < 54]
    assert torch.allclose(fixed[0, 5:25][:, lh_nodes], torch.tensor(-3.0))
    assert torch.allclose(fixed[1, 5:25][:, lh_nodes], torch.tensor(-2.0))
    keep = torch.ones_like(fixed, dtype=torch.bool)
    keep[:, 5:25, lh_nodes] = False
    assert torch.equal(fixed[keep], base[keep])                   # everything else unchanged


def test_default_loader_has_no_gap_filling():
    assert ds.LoaderConfig().max_gap_s == 0.0
