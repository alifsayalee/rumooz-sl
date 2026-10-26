"""Hassan test set: caption segmentation, caption matching, active-part trimming, extra test-set hook."""
import csv
import json

import numpy as np
import pytest

from rumooz_ml.hassan import (active_range, active_runs, caption_alternatives, caption_runs, match_caption,
                              merge_same_text, normalize_caption, number_value, rest_reference, wrist_rel)
from rumooz_ml.landmarks import LHAND, RHAND, P, empty_clip

VOCAB = {"1608": "brother", "1728": "sister", "1696": "mother", "6006": "One", "8032": "Four", "3702": "10",
         "3719": "first", "4386": "what?", "5937": "TRUE", "1442": "grey", "8060": "House", "4380": "welcome",
         "1157": "day", "1193": "today"}
ALIASES = {"elder brother": ("brother", "weak"), "grand mother": ("", "block"), "gray": ("grey", "strong"),
           "home": ("house", "weak")}


# ---------------------------------------------------------------- caption track
def _mask(word: int, on: bool = True, shape=(20, 40)):
    m = np.zeros(shape, bool)
    if on:
        m[5:15, 2 + 3 * word: 10 + 5 * word] = True
    return m


def test_caption_runs_splits_on_change_and_gap():
    seq = [_mask(0, False)] * 3 + [_mask(1)] * 5 + [_mask(4)] * 4 + [_mask(0, False)] * 3 + [_mask(2)] * 3
    runs = caption_runs(seq, min_pixels=10)
    assert [(r.start, r.end) for r in runs] == [(3, 7), (8, 11), (15, 17)]


def test_caption_runs_bridges_one_sample_dropout_and_glitch():
    glitch = _mask(1).copy()
    glitch[:, :] = False
    glitch[0:3, 30:40] = True  # something else bright for one sample (IoU 0 with the caption)
    seq = [_mask(1)] * 4 + [_mask(0, False)] + [_mask(1)] * 3 + [glitch] + [_mask(1)] * 3
    runs = caption_runs(seq, min_pixels=10, bridge=1)
    assert [(r.start, r.end) for r in runs] == [(0, 11)]


def test_caption_runs_drops_short_runs():
    seq = [_mask(1)] + [_mask(0, False)] * 3 + [_mask(2)] * 4
    runs = caption_runs(seq, min_pixels=10, min_len=2)
    assert [(r.start, r.end) for r in runs] == [(4, 7)]


def test_merge_same_text_merges_only_neighbours_with_same_text():
    segs = [{"caption_text": "Mother", "start_s": 1.0, "end_s": 3.0, "ocr_confidence": 0.8},
            {"caption_text": "mother!", "start_s": 3.2, "end_s": 5.0, "ocr_confidence": 0.95},
            {"caption_text": "Father", "start_s": 5.0, "end_s": 7.0, "ocr_confidence": 1.0},
            {"caption_text": "Father", "start_s": 9.0, "end_s": 10.0, "ocr_confidence": 1.0}]
    out = merge_same_text(segs, max_gap_s=0.6)
    assert [(s["caption_text"], s["start_s"], s["end_s"]) for s in out] == \
        [("Mother", 1.0, 5.0), ("Father", 5.0, 7.0), ("Father", 9.0, 10.0)]
    assert out[0]["ocr_confidence"] == 0.95


# ---------------------------------------------------------------- matching
def test_normalize_caption():
    assert normalize_caption("  Grand  Father ") == "grand father"
    assert normalize_caption("What?") == "what"
    assert normalize_caption("Wedding /Marriage") == "wedding / marriage"
    assert normalize_caption("E-mail") == "e mail"
    assert caption_alternatives("Wedding / Marriage") == ["wedding / marriage", "wedding", "marriage"]


def test_number_value():
    assert number_value("10") == 10 and number_value("ten") == 10 and number_value("One") == 1
    assert number_value("first") is None and number_value("100 thousand") is None


@pytest.mark.parametrize("caption,word,quality,rule", [
    ("Mother", "1696", "strong", "exact"),
    ("BROTHER", "1608", "strong", "exact"),
    ("Elder Brother", "1608", "weak", "alias"),
    ("Gray", "1442", "strong", "alias"),
    ("Home", "8060", "weak", "alias"),
    ("What?", "4386", "strong", "exact"),
    ("True", "5937", "strong", "exact"),
    ("1", "6006", "strong", "number"),
    ("4", "8032", "strong", "number"),
    ("Ten", "3702", "strong", "number"),
    ("10", "3702", "strong", "exact"),
    ("Day / Today", "1157", "weak", "alternative"),  # two of our words in one caption -> weak
])
def test_match_caption_hits(caption, word, quality, rule):
    m = match_caption(caption, VOCAB, ALIASES)
    assert m is not None and (m.word_id, m.quality, m.rule) == (word, quality, rule)


@pytest.mark.parametrize("caption", ["Grand Mother", "Grand Father", "Younger Sister", "Father", "100",
                                     "1st", "Mothers Day", "", "Welcome Home"])
def test_match_caption_misses(caption):
    assert match_caption(caption, VOCAB, ALIASES) is None


def test_alias_to_unknown_label_is_no_match():
    assert match_caption("Elder Brother", {"1": "sister"}, ALIASES) is None


# ---------------------------------------------------------------- active part
def _hassan_clip(T=90, active=(30, 55), fps=30.0):
    """Shoulders at y=0.4 (width 0.2); rest = hands clasped at the belly (y=0.65, in frame); signing raises
    the right wrist to the face (y=0.25) during `active`."""
    lm = empty_clip(T)
    lm[:, P["l_shoulder"], :2] = (0.6, 0.4)
    lm[:, P["r_shoulder"], :2] = (0.4, 0.4)
    lm[:, P["l_wrist"], :2] = (0.52, 0.65)
    lm[:, P["r_wrist"], :2] = (0.48, 0.65)
    a, b = active
    lm[a:b, P["r_wrist"], :2] = (0.45, 0.25)
    lm[:, LHAND, :2] = lm[:, [P["l_wrist"]], :2]
    lm[:, RHAND, :2] = lm[:, [P["r_wrist"]], :2]
    return lm


def test_active_range_finds_signing_with_hands_resting_in_frame():
    lm = _hassan_clip()
    s, e, method, n = active_range(lm, 30.0, pad_s=0.0, smooth=1)
    assert method == "rest" and n == 1
    assert abs(s - 30) <= 1 and abs(e - 54) <= 1


def test_active_range_uses_given_rest_reference_and_picks():
    lm = _hassan_clip(T=120, active=(20, 40))
    lm[70:95, P["r_wrist"], :2] = (0.45, 0.25)  # a second repetition after 1 s of rest
    lm[:, RHAND, :2] = lm[:, [P["r_wrist"]], :2]
    ref = rest_reference([wrist_rel(lm, 30.0)])
    assert np.allclose(ref[1], [-0.1, 1.25], atol=1e-6)
    s, e, _, n = active_range(lm, 30.0, rest_ref=ref, pad_s=0.0, smooth=1)
    assert n == 2 and abs(s - 20) <= 1 and abs(e - 94) <= 1
    s1, e1, _, _ = active_range(lm, 30.0, rest_ref=ref, pad_s=0.0, smooth=1, pick="first")
    assert abs(s1 - 20) <= 1 and abs(e1 - 39) <= 1
    s2, e2, _, _ = active_range(lm, 30.0, rest_ref=ref, pad_s=0.0, smooth=1, pick="longest")
    assert abs(s2 - 70) <= 1 and abs(e2 - 94) <= 1


def test_active_range_ignores_wrists_without_detected_hands():
    lm = _hassan_clip()
    lm[:, RHAND, :] = np.nan  # pose wrist still "moves", but the hand is never detected
    s, e, method, n = active_range(lm, 30.0, smooth=1)
    assert (s, e, method, n) == (0, len(lm) - 1, "whole", 0)


def test_active_range_no_pose_is_whole():
    assert active_range(empty_clip(10), 30.0)[:3] == (0, 9, "whole")


def test_active_runs_merge_and_min_len():
    d = np.zeros(100)
    d[10:20] = 1
    d[25:40] = 1   # gap of 5 frames (< 0.5 s at 30 fps) -> merged
    d[80:83] = 1   # 3 frames < 0.25 s -> dropped
    assert active_runs(d, 30.0, 0.5, 0.25, 0.5) == [(10, 39)]


# ---------------------------------------------------------------- extra test sets (opt-in eval hook)
def test_extra_test_set_loading_and_metric_names(tmp_path):
    from rumooz_ml.extra_tests import load_test_sets, metric_names, rename_metrics, resolve_npz
    from rumooz_ml.landmarks_io import save_clip_v2

    root = tmp_path / "lm"
    (root / "hassan").mkdir(parents=True)
    lm = _hassan_clip()
    save_clip_v2(root / "hassan" / "v_00.npz", lm, {"fps": 30.0, "width": 1920, "height": 1080,
                                                    "n_frames": len(lm), "signer_id": "hassan"})
    pairs = tmp_path / "pairs.csv"
    with open(pairs, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["word_id", "english_label", "npz_path", "start_frame", "end_frame"])
        w.writerow(["1696", "mother", "data/landmarks/hassan/v_00.npz", "25", "60"])
        w.writerow(["1608", "brother", "data/landmarks/hassan/missing.npz", "", ""])
    (tmp_path / "subsets.json").write_text(json.dumps({"note": "x", "clean": ["1696"]}), encoding="utf-8")
    assert resolve_npz("data/landmarks/hassan/a.npz", root) == root / "hassan" / "a.npz"
    assert resolve_npz("hassan/a.npz", root) == root / "hassan" / "a.npz"
    sets = load_test_sets([{"name": "hassan", "pairs_csv": str(pairs), "subsets_json": "subsets.json"}],
                          tmp_path, root, log=lambda *_: None)
    ts = sets["hassan"]
    assert len(ts["examples"]) == 1 and len(ts["missing"]) == 1
    ex = ts["examples"][0]
    assert (ex.word_id, ex.start, ex.end, ex.signer_id) == ("1696", 25, 60, "hassan")
    assert tuple(ex.x.shape)[0] == 2 and tuple(ex.x.shape)[2] == 27
    assert metric_names(sets) == ["hassan", "hassan_clean"]
    assert rename_metrics({"top1": 0.5, "top5": 1.0, "n_test": 2, "top1_clean": 1.0, "n_test_clean": 1}, "hassan") == \
        {"top1_hassan": 0.5, "top5_hassan": 1.0, "n_test_hassan": 2, "top1_hassan_clean": 1.0, "n_test_hassan_clean": 1}
    assert load_test_sets(None, tmp_path, root) == {}


def test_hassan_configs_are_consistent():
    """The committed Hassan CSVs reference our words and valid time ranges."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    pairs_p = root / "configs" / "hassan_test_pairs.csv"
    if not pairs_p.exists():
        pytest.skip("configs/hassan_test_pairs.csv not built yet")
    ours = {r["word_id"] for r in csv.DictReader(open(root / "configs" / "test_pairs_100.csv", encoding="utf-8"))}
    rows = list(csv.DictReader(open(pairs_p, encoding="utf-8")))
    assert len({r["word_id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["word_id"] in ours
        assert r["match_quality"] in ("strong", "weak")
        assert float(r["caption_start"]) <= float(r["start"]) < float(r["end"]) <= float(r["caption_end"]) + 0.05
        if r["start_frame"]:
            assert 0 <= int(r["start_frame"]) <= int(r["end_frame"])
    segs = list(csv.DictReader(open(root / "configs" / "hassan_segments.csv", encoding="utf-8")))
    for s in segs:
        assert float(s["start_s"]) < float(s["end_s"])


def test_run_one_extra_tests_add_metrics_without_changing_main_results(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from rumooz_ml import openhands_compat as oh
    from rumooz_ml import train as tr
    from rumooz_ml.dataset import Example

    if not oh.OPENHANDS_DIR.exists():
        pytest.skip("third_party/OpenHands not cloned")
    cfg_path = oh.OPENHANDS_DIR / "examples" / "configs" / "include" / "st_gcn.yaml"
    rng = np.random.default_rng(0)

    def ex(w, src, k=1):
        return Example(str(w), str(w), src, tmp_path / f"{src}{w}.npz", 0, 1, k,
                       x=torch.tensor(rng.normal(size=(2, 20, 27)), dtype=torch.float32) + w)
    pool = [ex(w, "psl_dictionary", k) for w in range(3) for k in (1, 2)]
    test = [ex(w, "hfad") for w in range(3)]
    extra = {"hassan": {"examples": [ex(0, "hassan"), ex(2, "hassan"), ex(9, "hassan")],  # 9: not a class -> dropped
                        "subsets": {"clean": {"0"}}}}
    spec = {"kind": "openhands", "config": str(cfg_path), "ckpt": None}
    cfg = tr.TrainConfig(epochs=1, batch_size=3, augment=False, log_every=0, bn_recalibrate=False)
    kw = dict(device=torch.device("cpu"), log=lambda *_: None)
    a = tr.run_one("s", spec, 1, 0, pool, test, ["0", "1", "2"], cfg, tmp_path, out_dir=tmp_path / "a", **kw)
    b = tr.run_one("s", spec, 1, 0, pool, test, ["0", "1", "2"], cfg, tmp_path, out_dir=tmp_path / "b",
                   extra_tests=extra, **kw)
    assert a["top1"] == b["top1"] and a["top5"] == b["top5"]
    assert "top1_hassan" not in a
    assert b["n_test_hassan"] == 2 and b["n_test_hassan_clean"] == 1 and 0 <= b["top1_hassan"] <= 1
    assert np.load(tmp_path / "b" / "s__shots-1__seed-0__hassan__logits.npy").shape == (2, 3)
    rows = list(csv.DictReader(open(tmp_path / "b" / "s__shots-1__seed-0__hassan__pred.csv", encoding="utf-8")))
    assert [r["word_id"] for r in rows] == ["0", "2"]
    agg = tr.aggregate([b], ["hassan", "hassan_clean"])
    assert "top1_hassan_mean" in agg[0] and "top1_hassan_clean_mean" in agg[0]


def test_adaptive_threshold_splits_half_raised_repetitions():
    """Hands only half-lowered between the two repetitions (\"1 Month\") must still split them."""
    d = np.full(200, 0.3)
    d[20:80] = 1.6
    d[80:120] = 0.6     # between repetitions: hand half-raised, above a fixed 0.5 threshold
    d[120:180] = 1.6
    s, e, _, n = active_range_from_signal(d)
    assert n == 2 and abs(s - 20) <= 1 and abs(e - 79) <= 1


def active_range_from_signal(d, fps=30.0):
    from rumooz_ml.hassan import adaptive_threshold

    runs = active_runs(d, fps, adaptive_threshold(d), 0.25, 0.5)
    return runs[0][0], runs[0][1], "rest", len(runs)


def test_hassan_eval_score_matches_in_run_extra_test(tmp_path, monkeypatch):
    """Re-scoring a saved <run>__model.pt (scripts/hassan_eval.py score) gives the same Hassan scores as the
    in-run eval.extra_test_sets hook."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    import importlib.util
    from pathlib import Path

    from rumooz_ml import openhands_compat as oh
    from rumooz_ml import train as tr
    from rumooz_ml.dataset import Example, LoaderConfig
    from rumooz_ml.extra_tests import load_test_set
    from rumooz_ml.landmarks_io import save_clip_v2

    if not oh.OPENHANDS_DIR.exists():
        pytest.skip("third_party/OpenHands not cloned")
    root = tmp_path / "lm"
    (root / "hassan").mkdir(parents=True)
    pairs = tmp_path / "pairs.csv"
    with open(pairs, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["word_id", "english_label", "npz_path", "start_frame", "end_frame"])
        for k, wid in enumerate(["0", "2"]):
            lm = _hassan_clip(active=(20 + 5 * k, 60))
            save_clip_v2(root / "hassan" / f"v_{k}.npz", lm, {"fps": 30.0, "width": 1920, "height": 1080,
                                                             "n_frames": len(lm)})
            w.writerow([wid, wid, f"data/landmarks/hassan/v_{k}.npz", "10", "70"])
    spec = {"name": "hassan", "pairs_csv": str(pairs), "source": "hassan", "signer_id": "hassan"}
    lcfg = {"missing_xy": [-3.78, -2.94]}
    ts = load_test_set(spec, tmp_path, root, LoaderConfig(missing_xy=(-3.78, -2.94)), log=lambda *_: None)
    rng = np.random.default_rng(2)
    pool = [Example(str(w), str(w), "psl_dictionary", tmp_path / f"{w}.npz", 0, 1, k,
                    x=torch.tensor(rng.normal(size=(2, 20, 27)), dtype=torch.float32) + w) for w in range(3) for k in (1, 2)]
    cfg_path = oh.OPENHANDS_DIR / "examples" / "configs" / "include" / "st_gcn.yaml"
    mspec = {"kind": "openhands", "config": str(cfg_path), "ckpt": None}
    cfg = tr.TrainConfig(epochs=1, batch_size=3, augment=False, log_every=0, save_checkpoint=True)
    out = tmp_path / "run"
    tr.run_one("s", mspec, 1, 0, pool, pool[:1], ["0", "1", "2"], cfg, tmp_path, out_dir=out,
               device=torch.device("cpu"), log=lambda *_: None, meta={"loader_cfg": lcfg},
               extra_tests={"hassan": ts})
    in_run = np.load(out / "s__shots-1__seed-0__hassan__logits.npy")
    (out / "s__shots-1__seed-0__hassan__pred.csv").unlink()
    sp = importlib.util.spec_from_file_location("hassan_eval", Path(__file__).resolve().parents[1] / "scripts" / "hassan_eval.py")
    he = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(he)
    monkeypatch.setattr(he, "SPEC", spec)
    he.score(out, tmp_path, root)
    rescored = np.load(out / "s__shots-1__seed-0__hassan__logits.npy")
    assert rescored.shape == in_run.shape == (2, 3)
    assert np.allclose(rescored, in_run, atol=0.02)           # fp16 weights
    res = json.loads((out / "s__shots-1__seed-0__hassan.json").read_text(encoding="utf-8"))
    assert res["n_test"] == 2
