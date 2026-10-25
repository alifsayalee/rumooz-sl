"""scripts/extract_landmarks_v2.py and rumooz_ml/landmarks_io.py (mediapipe is mocked)."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import extract_v2_helpers as H
from rumooz_ml.landmarks import N_LANDMARKS, empty_clip, load_clip, save_clip
from rumooz_ml.landmarks_io import atomic_savez, load_extras, save_clip_v2, validate_clip

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("extract_landmarks_v2", ROOT / "scripts" / "extract_landmarks_v2.py")
X = importlib.util.module_from_spec(_spec)
sys.modules["extract_landmarks_v2"] = X
_spec.loader.exec_module(X)


def _lm(T=5):
    lm = empty_clip(T)
    lm[:, :33] = 0.5
    return lm


# ---------------- landmarks_io ----------------

def test_v2_file_is_readable_by_old_loader(tmp_path):
    p = tmp_path / "a.npz"
    vis = np.full((5, 33), 0.9, np.float32)
    save_clip_v2(p, _lm(), {"fps": 25.0, "n_frames": 5}, vis=vis, t_ms=np.arange(5) * 40.0,
                 luma=np.array([0, 10.4, 100, 200, 300]))
    lm, meta = load_clip(p)  # base loader ignores the extras
    assert lm.shape == (5, N_LANDMARKS, 3) and meta["format_version"] == 2
    ex = load_extras(p)
    assert set(ex) == {"vis", "t_ms", "luma"}
    assert ex["vis"].dtype == np.float16 and ex["vis"].shape == (5, 33)
    assert ex["t_ms"].dtype == np.float64 and ex["t_ms"][-1] == 160.0
    assert ex["luma"].tolist() == [0, 10, 100, 200, 255]
    assert validate_clip(p) is None
    assert not list(tmp_path.glob("*.tmp"))


def test_old_files_have_no_extras(tmp_path):
    p = tmp_path / "old.npz"
    save_clip(p, _lm(), {"fps": 25.0, "n_frames": 5})
    assert load_extras(p) == {}
    assert validate_clip(p) is None


def test_validate_rejects_broken_files(tmp_path):
    good = tmp_path / "good.npz"
    save_clip_v2(good, _lm(8), {"n_frames": 8})
    trunc = tmp_path / "trunc.npz"
    trunc.write_bytes(good.read_bytes()[:200])
    assert validate_clip(trunc).startswith("unreadable")
    wrong_n = tmp_path / "wrong_n.npz"
    save_clip(wrong_n, _lm(8), {"n_frames": 9})
    assert "n_frames" in validate_clip(wrong_n)
    wrong_shape = tmp_path / "shape.npz"
    np.savez_compressed(wrong_shape, lm=np.zeros((4, 75, 3), np.float16), meta=json.dumps({}))
    assert "bad lm" in validate_clip(wrong_shape)
    wrong_dtype = tmp_path / "dtype.npz"
    np.savez_compressed(wrong_dtype, lm=np.zeros((4, N_LANDMARKS, 3), np.float32), meta=json.dumps({}))
    assert "bad lm" in validate_clip(wrong_dtype)
    bad_vis = tmp_path / "vis.npz"
    np.savez_compressed(bad_vis, lm=np.zeros((4, N_LANDMARKS, 3), np.float16), meta=json.dumps({}),
                        vis=np.zeros((3, 33), np.float16))
    assert "bad vis" in validate_clip(bad_vis)


def test_atomic_write_keeps_old_file_on_failure(tmp_path, monkeypatch):
    p = tmp_path / "x.npz"
    save_clip_v2(p, _lm(3), {"n_frames": 3})
    before = p.read_bytes()

    def boom(f, **kw):
        f.write(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(np, "savez_compressed", boom)
    with pytest.raises(RuntimeError):
        atomic_savez(p, lm=np.zeros(1))
    assert p.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(ValueError):
        save_clip_v2(p, _lm(3), vis=np.zeros((2, 33)))


# ---------------- extraction with a fake mediapipe on a tiny synthetic video ----------------

def _fake_mediapipe(monkeypatch):
    class Pt:
        def __init__(self, x, y, z=0.0, visibility=None):
            self.x, self.y, self.z = x, y, z
            if visibility is not None:
                self.visibility = visibility

    class LmList:
        def __init__(self, pts):
            self.landmark = pts

    class Holistic:
        def __init__(self, **kw):
            self.i = 0

        def process(self, rgb):
            i, self.i = self.i, self.i + 1
            bright = rgb.mean() > 20
            res = types.SimpleNamespace(pose_landmarks=None, left_hand_landmarks=None,
                                        right_hand_landmarks=None, face_landmarks=None)
            if bright:  # no detections on black frames, like the real fades
                res.pose_landmarks = LmList([Pt(0.5, 0.5, 0, 0.8) for _ in range(33)])
                res.face_landmarks = LmList([Pt(0.5, 0.3) for _ in range(478)])  # iris points dropped
                if i % 2:
                    res.right_hand_landmarks = LmList([Pt(0.4, 0.6) for _ in range(21)])
            return res

        def close(self):
            pass

    mp = types.ModuleType("mediapipe")
    mp.__version__ = "0.0-fake"
    mp.solutions = types.SimpleNamespace(holistic=types.SimpleNamespace(Holistic=Holistic))
    monkeypatch.setitem(sys.modules, "mediapipe", mp)


def _tiny_video(path: Path, n=12, fps=25.0):
    cv2 = pytest.importorskip("cv2")
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for i in range(n):
        level = 0 if i in (0, n - 1) else 150
        vw.write(np.full((48, 64, 3), level, np.uint8))
    vw.release()
    return path


def test_extract_video_writes_v2_arrays(tmp_path, monkeypatch):
    _fake_mediapipe(monkeypatch)
    vid = _tiny_video(tmp_path / "videos" / "c" / "1-x.avi")
    out = tmp_path / "lm" / "c" / "1-x.npz"
    r = X._job((str(vid), str(out), "legacy", None, 2))
    assert r["status"] == "ok", r
    lm, meta = load_clip(out)
    ex = load_extras(out)
    T = meta["n_frames"]
    assert T == 12 and lm.shape == (12, N_LANDMARKS, 3)
    assert np.isnan(lm[0]).all() and np.isnan(lm[-1]).all()  # black frames: nothing detected
    assert not np.isnan(lm[1:-1, :33]).any() and not np.isnan(lm[1:-1, 75:]).any()
    assert ex["vis"].shape == (12, 33) and np.isnan(ex["vis"][0]).all()
    assert np.allclose(ex["vis"][1:-1].astype(np.float32), 0.8, atol=1e-3)
    assert ex["t_ms"].shape == (12,) and ex["luma"].shape == (12,)
    assert ex["luma"][0] < 10 and ex["luma"][5] > 100
    assert meta["format_version"] == 2 and meta["pose_rate"] == pytest.approx(10 / 12)
    assert validate_clip(out) is None


def test_resume_validates_existing_files(tmp_path, monkeypatch):
    _fake_mediapipe(monkeypatch)
    vids = tmp_path / "videos"
    for name in ("1-good", "2-broken", "3-new"):
        _tiny_video(vids / "c" / f"{name}.avi", n=4)
    out = tmp_path / "lm"
    save_clip_v2(out / "c" / "1-good.npz", _lm(4), {"n_frames": 4})
    (out / "c" / "2-broken.npz").write_bytes(b"PK\x03\x04 truncated")
    jobs, skipped, redo = X.plan_jobs(vids, out, "legacy", None, 2, log=lambda *a: None)
    assert skipped == 1 and redo == 1
    assert sorted(Path(j[0]).stem for j in jobs) == ["2-broken", "3-new"]

    with X.Report(out / X.REPORT_NAME) as rep:
        X.run_jobs(jobs[:1], 0, rep.write)
    with X.Report(out / X.REPORT_NAME) as rep:  # appending in a later run: header written once
        X.run_jobs(jobs[1:], 0, rep.write)
    lines = (out / X.REPORT_NAME).read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("finished_at,video") and len(lines) == 3
    assert all(",ok," in ln for ln in lines[1:])
    assert validate_clip(out / "c" / "2-broken.npz") is None


# ---------------- process pool: submit / as_completed, BrokenProcessPool restart ----------------

def _jobs(tmp_path, names):
    return [(str(tmp_path / f"{n}.mp4"), str(tmp_path / "out" / f"{n}.npz")) for n in names]


def test_pool_restarts_after_worker_crash(tmp_path):
    results = []
    restarts = X.run_jobs(_jobs(tmp_path, ["a", "b", "crash", "d", "e"]), 2, results.append,
                          job_fn=H.crash_once_job, log=lambda *a: None)
    assert restarts >= 1
    by_video = {Path(r["video"]).stem: r for r in results}
    assert sorted(by_video) == ["a", "b", "crash", "d", "e"]
    assert all(r["status"] == "ok" for r in results)
    assert by_video["crash"]["attempts"] == 2


def test_pool_gives_up_after_max_attempts(tmp_path):
    results = []
    restarts = X.run_jobs(_jobs(tmp_path, ["a", "crash", "c"]), 1, results.append,
                          job_fn=H.always_crash_job, max_attempts=2, log=lambda *a: None)
    status = {Path(r["video"]).stem: r["status"] for r in results}
    assert status == {"a": "ok", "crash": "crashed", "c": "ok"} and restarts == 2


def test_pool_normal_run(tmp_path):
    results = []
    assert X.run_jobs(_jobs(tmp_path, list("abcd")), 2, results.append, job_fn=H.ok_job) == 0
    assert len(results) == 4 and all(r["attempts"] == 1 for r in results)
