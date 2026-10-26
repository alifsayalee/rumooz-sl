"""M5: opt-in data fixes, augmentations, two-stage fine-tuning, saved class scores, workers.

Backward compatibility is checked against the code of commit a54b093 (the M3/M4 code that produced the M3
results and that the M4 runs use), read from git: with every M5 option off, the shot selection, example
building, augmentation and the training loop must give bit-identical results.
"""
import csv
import importlib.util
import json
import subprocess
import sys
import types
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from rumooz_ml import augment27 as A27, dataset as ds, openhands_compat as oh

torch = pytest.importorskip("torch")
pytest.importorskip("omegaconf")
from rumooz_ml import train as tr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "a54b093"
needs_oh = pytest.mark.skipif(not oh.OPENHANDS_DIR.exists(), reason="third_party/OpenHands not cloned")
INCLUDE_STGCN_CFG = oh.OPENHANDS_DIR / "examples" / "configs" / "include" / "st_gcn.yaml"
SPOT = (-3.78, -2.94)
CPU = torch.device("cpu")


def _baseline(module: str):
    """rumooz_ml/<module>.py as of BASE_COMMIT, imported as a stand-alone module (relative imports -> rumooz_ml)."""
    try:
        src = subprocess.check_output(["git", "show", f"{BASE_COMMIT}:rumooz_ml/{module}.py"], cwd=ROOT,
                                      stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
    except Exception:
        pytest.skip("git history not available")
    src = src.replace("from . import ", "from rumooz_ml import ").replace("from .", "from rumooz_ml.")
    mod = types.ModuleType(f"baseline_{module}")
    mod.__file__ = str(ROOT / "rumooz_ml" / f"{module}.py")
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def _clip(t=40, seed=0, missing_frames=()):
    """A normalised-looking (2, T, 27) clip: shoulders at (+-0.5, 0), elbows below, hands near the wrists;
    the right hand missing in `missing_frames` (at the missing spot)."""
    rng = np.random.default_rng(seed)
    p = np.zeros((t, 27, 2), np.float32)
    p[:, A27.NOSE] = (0, -0.8)
    p[:, A27.L_EYE] = (0.15, -0.9)
    p[:, A27.R_EYE] = (-0.15, -0.9)
    p[:, A27.L_SH] = (0.5, 0)
    p[:, A27.R_SH] = (-0.5, 0)
    p[:, A27.L_EL] = (0.7, 1.0)
    p[:, A27.R_EL] = (-0.7, 1.0)
    p[:, A27.L_WR] = (0.4, 1.6)
    p[:, A27.R_WR] = (-0.3, 0.6)
    for h in (A27.L_HAND, A27.R_HAND):
        p[:, h[1:]] = p[:, h[:1]] + rng.normal(0, 0.15, (t, 9, 2)).astype(np.float32)
    p += rng.normal(0, 0.01, p.shape).astype(np.float32)
    x = torch.from_numpy(p).permute(2, 0, 1).contiguous()
    for f in missing_frames:
        x[0, f, A27.R_HAND] = SPOT[0]
        x[1, f, A27.R_HAND] = SPOT[1]
    return x


def _m5cfg(**kw):
    return tr.TrainConfig(aug_missing_xy=SPOT, **kw)


# ------------------------------------------------------------------ backward compatibility (git baseline)

def test_trainconfig_m3_fields_unchanged_and_m5_fields_off():
    old = asdict(_baseline("train").TrainConfig())
    new = asdict(tr.TrainConfig())
    assert {k: new[k] for k in old} == old
    assert not A27.enabled(tr.TrainConfig()) and tr.n_freeze_epochs(tr.TrainConfig()) == 0
    switches = ("mirror_p", "stretch_p", "bottom_crop_p", "hand_drop_p", "jitter_std", "frame_drop_p",
                "freeze_epochs", "freeze_frac")
    assert all(new[k] == 0 for k in switches) and new["aug_missing_xy"] is None


def test_select_shots_identical_to_baseline_without_m5_options():
    old = _baseline("dataset")
    pool = [ds.Example(str(w), str(w), "psl_dictionary", Path(f"{w}.npz"), 0, 1, k, stats={"duplicate_take": w % 7 == 0})
            for w in range(30) for k in (1, 2)]
    for shots in (1, 2, "all"):
        for seed in range(5):
            a = [(e.word_id, e.take) for e in old.select_shots(pool, shots, seed)]
            b = [(e.word_id, e.take) for e in ds.select_shots(pool, shots, seed)]
            assert a == b
            # all_only: k-shot draws identical to M3 even with variant takes in the pool
            pv = pool + [ds.Example("3", "3", "psl_dictionary", Path("3-v2.npz"), 0, 1, k, variant=2) for k in (1, 2)]
            c = [(e.word_id, e.take) for e in ds.select_shots(pv, shots, seed, extra_variants="all_only")
                 if not e.variant]
            assert c == a


@needs_oh
def test_augment_identical_to_baseline_with_m3_settings():
    old = _baseline("train")
    cfg_old, cfg_new = old.TrainConfig(), tr.TrainConfig()
    for seed in range(3):
        x = _clip(seed=seed, missing_frames=range(5, 12))
        tr.seed_everything(seed)
        a = [old.augment(x, cfg_old) for _ in range(4)]
        tr.seed_everything(seed)
        b = [tr.augment(x, cfg_new) for _ in range(4)]
        assert all(torch.equal(u, v) for u, v in zip(a, b))


@needs_oh
@pytest.mark.parametrize("kind", ["full", "dpc"])
def test_train_model_identical_to_baseline_with_m3_settings(kind):
    old = _baseline("train")
    xs = [_clip(t=20 + i, seed=i, missing_frames=range(3, 7)) + (i % 3) * 0.3 for i in range(9)]
    ys = [i % 3 for i in range(9)]

    def run(mod):
        tr.seed_everything(1)
        m = oh.build_model(INCLUDE_STGCN_CFG, 3) if kind == "full" else oh.build_dpc_finetuner(3)
        cfg = mod.TrainConfig(epochs=3, batch_size=4, log_every=0)
        out = mod.train_model(m, xs, ys, kind, cfg, CPU, pretrained=True, log=lambda *_: None)
        return out, {k: v.clone() for k, v in m.state_dict().items()}

    (lo, so), (ln, sn) = run(old), run(tr)
    assert lo["step"] == ln["step"] and lo["epoch"] == ln["epoch"]
    assert so.keys() == sn.keys() and all(torch.equal(so[k], sn[k]) for k in so)


@needs_oh
def test_build_examples_identical_to_baseline_on_real_data():
    pairs = [r for r in ds.read_pairs(ROOT / "configs" / "test_pairs_100.csv", ROOT / "data" / "landmarks")
             if Path(r["psl_npz"]).exists() and r["hfad_npz"] and Path(r["hfad_npz"]).exists()]
    if len(pairs) < 3:
        pytest.skip("landmarks not available")
    pick = [r for r in pairs if r["word_id"] in ("4092", "8037", "1162")] or pairs[:3]
    old = _baseline("dataset")
    cfg = ds.LoaderConfig(missing_xy=SPOT)
    a_tr, a_te, a_rep = old.build_examples(pick, cfg, log=lambda *_: None)
    b_tr, b_te, b_rep = ds.build_examples(pick, cfg, log=lambda *_: None)
    assert [(e.word_id, e.start, e.end, e.split_method) for e in a_tr] == [(e.word_id, e.start, e.end, e.split_method) for e in b_tr]
    assert all(torch.equal(u.x, v.x) for u, v in zip(a_tr + a_te, b_tr + b_te))
    assert a_rep == b_rep


def test_resume_accepts_runs_made_before_m5_options_existed():
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_grid as tg

    old_cfg = asdict(_baseline("train").TrainConfig(epochs=200))
    now = json.loads(json.dumps({"train_cfg": asdict(tr.TrainConfig(epochs=200)), "data_hash": "x"}, default=str))
    assert tg.same_settings({"train_cfg": json.loads(json.dumps(old_cfg)), "data_hash": "x"}, now) == []
    now2 = json.loads(json.dumps({"train_cfg": asdict(tr.TrainConfig(epochs=200, mirror_p=0.5))}, default=str))
    assert tg.same_settings({"train_cfg": json.loads(json.dumps(old_cfg))}, now2) == ["train_cfg"]


# ------------------------------------------------------------------ data fixes

def test_dedupe_duplicate_takes_and_variant_modes():
    pool = [ds.Example(str(w), str(w), "psl_dictionary", Path(f"{w}.npz"), 0, 1, k, stats={"duplicate_take": w == 1})
            for w in range(3) for k in (1, 2)]
    var = [ds.Example("2", "2", "psl_dictionary", Path("2-v2.npz"), 0, 1, k, stats={}, variant=2) for k in (1, 2)]
    two = ds.select_shots(pool, 2, 0, dedupe_duplicate_takes=True)
    assert [(e.word_id, e.take) for e in two] == [("0", 1), ("0", 2), ("1", 1), ("2", 1), ("2", 2)]
    assert len(ds.select_shots(pool, 1, 0, dedupe_duplicate_takes=True)) == 3   # 1-shot unaffected
    allv = ds.select_shots(pool + var, "all", 0, dedupe_duplicate_takes=True, extra_variants="all_only")
    assert len(allv) == 7 and sum(e.variant for e in allv) == 4
    assert len(ds.select_shots(pool + var, 2, 0, extra_variants="all_only")) == 6
    assert len(ds.select_shots(pool + var, 1, 0, extra_variants="always")) == 5
    assert len(ds.select_shots(pool + var, "all", 0)) == 6                        # off: variants ignored
    with pytest.raises(ValueError):
        ds.select_shots(pool, 1, 0, extra_variants="sometimes")


def test_split_overrides_reader_and_checks(tmp_path):
    p = tmp_path / "o.csv"
    p.write_text("word_id,video,take,start_frame,end_frame,note\n1,1-a,2,50,80,x\n1,1-a,1,10,40,x\n"
                 "2,2-b-v2,1,5,9,y\n", encoding="utf-8")
    assert ds.read_split_overrides(p) == {"1-a": [(10, 40), (50, 80)], "2-b-v2": [(5, 9)]}
    assert ds.read_split_overrides(None) == {} and ds.read_split_overrides(tmp_path / "none.csv") == {}
    p.write_text("word_id,video,take,start_frame,end_frame\n1,1-a,1,10,60\n1,1-a,2,50,80\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        ds.read_split_overrides(p)
    p.write_text("word_id,video,take,start_frame,end_frame\n1,1-a,2,10,60\n", encoding="utf-8")
    with pytest.raises(ValueError, match="1..n"):
        ds.read_split_overrides(p)


def test_repo_split_overrides_cover_the_fallback_takes_and_variants():
    o = ds.read_split_overrides(ROOT / "configs" / "split_overrides.csv")
    for stem in ("4092-all", "4324-how-question", "248-now", "8046-start", "5751-new", "5558-easy", "5478-busy"):
        assert len(o[stem]) == 2
    rows = list(csv.DictReader(open(ROOT / "configs" / "extra_variants.csv", encoding="utf-8")))
    assert sorted(r["word_id"] for r in rows) == sorted(["3719", "4072", "4079", "4981", "5312", "5314"])
    for r in rows:
        assert len(o[Path(r["npz_path"]).stem]) == 2


def test_build_examples_overrides_and_variants(tmp_path):
    from conftest import make_clip

    lr = tmp_path / "lm"
    (lr / "psl_dictionary" / "1-x").mkdir(parents=True)
    (lr / "psl_dictionary_variants" / "1-x").mkdir(parents=True)
    t = 90
    wy = np.full(t, 0.85, np.float32)
    wy[15:35] = 0.45
    wy[55:75] = 0.45
    for path in (lr / "psl_dictionary" / "1-x" / "7-a.npz", lr / "psl_dictionary_variants" / "1-x" / "7-a-v2.npz"):
        np.savez_compressed(path, lm=make_clip(t, wrist_y=wy).astype(np.float16),
                            meta=json.dumps({"fps": 25.0, "width": 1280, "height": 720}))
    pairs = [{"word_id": "7", "label": "a", "psl_npz": lr / "psl_dictionary" / "1-x" / "7-a.npz", "hfad_npz": None}]
    base, _, _ = ds.build_examples(pairs, log=lambda *_: None)
    assert [e.split_method for e in base] == ["rest", "rest"]
    over, _, rep = ds.build_examples(pairs, log=lambda *_: None, split_overrides={"7-a": [(10, 40), (50, 80)]},
                                     extra_variants=ds.read_extra_variants(None, lr) + [
                                         {"word_id": "7", "label": "a", "variant": 2,
                                          "psl_npz": lr / "psl_dictionary_variants" / "1-x" / "7-a-v2.npz"},
                                         {"word_id": "99", "label": "z", "variant": 2, "psl_npz": lr / "absent.npz"}])
    assert [(e.start, e.end, e.split_method, e.variant) for e in over[:2]] == [(10, 40, "override", 0), (50, 80, "override", 0)]
    assert [e.variant for e in over[2:]] == [2, 2] and len(over) == 4            # word 99 not in pairs: ignored
    assert over[0].x.shape[1] == 31 and rep["extra_variants"][0]["npz"] == "7-a-v2.npz"
    with pytest.raises(ValueError, match="outside"):
        ds.build_examples(pairs, log=lambda *_: None, split_overrides={"7-a": [(10, 400)]})


# ------------------------------------------------------------------ augmentations (27-point space)

def _miss(x):
    return A27.missing_mask(x, SPOT)


def test_mirror_swaps_sides_flips_x_and_keeps_missing():
    x = _clip(missing_frames=[3, 4])
    y = A27.mirror(x, SPOT)
    assert torch.allclose(y[0, :, A27.L_SH], -x[0, :, A27.R_SH]) and torch.equal(y[1, :, A27.L_EL], x[1, :, A27.R_EL])
    assert _miss(y)[[3, 4]][:, A27.L_HAND].all() and not _miss(y)[[3, 4]][:, A27.R_HAND].any()
    assert torch.equal(A27.mirror(y, SPOT), x)                     # mirroring twice = identity
    assert int(_miss(y).sum()) == int(_miss(x).sum())


def test_hand_dropout_marks_one_stretch_with_the_missing_spot():
    np.random.seed(0)
    x = _clip(t=50)
    for _ in range(20):
        y = A27.hand_dropout(x, SPOT, both_p=0.5, frac=(0.2, 0.4))
        m = _miss(y)
        frames = m.any(dim=1).nonzero().flatten()
        assert 10 <= len(frames) <= 20 and int(frames[-1] - frames[0]) + 1 == len(frames)   # one contiguous stretch
        assert not m[:, :7].any()                                                            # pose never dropped
        hands = m[frames][:, 7:]
        assert hands[:, :10].all(1).all() or hands[:, 10:].all(1).all()                      # whole hands
        assert torch.equal(y[:, ~m], x[:, ~m])                                               # rest untouched
        assert torch.all(y[0][m] == SPOT[0]) and torch.all(y[1][m] == SPOT[1])


def test_bottom_crop_removes_whole_hands_below_the_line():
    np.random.seed(1)
    x = _clip()  # left wrist at y=1.6, right wrist at y=0.6
    y = A27.bottom_crop(x, SPOT, y_range=(1.2, 1.2))
    m = _miss(y)
    assert m[:, A27.L_HAND].all() and not m[:, A27.R_HAND].any() and not m[:, :7].any()
    y2 = A27.bottom_crop(x, SPOT, y_range=(0.5, 0.5), pose=True)
    assert _miss(y2)[:, A27.R_HAND].all() and _miss(y2)[:, A27.L_EL].all() and not _miss(y2)[:, A27.L_SH].any()
    y3 = A27.bottom_crop(x, SPOT, y_range=(5.0, 5.0))
    assert torch.equal(y3, x)


def test_body_stretch_keeps_shoulders_and_missing_and_scales_segments():
    np.random.seed(2)
    x = _clip(missing_frames=range(0, 10))
    y = A27.body_stretch(x, SPOT, std=0.2)
    assert torch.equal(y[:, :, [A27.L_SH, A27.R_SH]], x[:, :, [A27.L_SH, A27.R_SH]])   # normalisation unit exact
    assert torch.equal(_miss(y), _miss(x))
    up_x = (x[:, :, A27.L_EL] - x[:, :, A27.L_SH]).norm(dim=0)
    up_y = (y[:, :, A27.L_EL] - y[:, :, A27.L_SH]).norm(dim=0)
    ratio = up_y / up_x
    assert torch.allclose(ratio, ratio[0].expand_as(ratio), atol=1e-4) and abs(float(ratio[0]) - 1) > 1e-3
    hand_x = (x[:, 20:, A27.L_HAND[3]] - x[:, 20:, A27.L_WR]).norm(dim=0)            # hand shape kept (scaled)
    hand_y = (y[:, 20:, A27.L_HAND[3]] - y[:, 20:, A27.L_WR]).norm(dim=0)
    assert torch.allclose(hand_y / hand_x, (hand_y / hand_x)[0].expand_as(hand_x), atol=1e-4)


def test_jitter_and_frame_drop():
    np.random.seed(3)
    x = _clip(missing_frames=range(5))
    y = A27.jitter(x, SPOT, std=0.05)
    m = _miss(x)
    assert torch.equal(_miss(y), m) and 0.03 < float((y - x)[:, ~m].std()) < 0.07
    z = A27.frame_drop(x, max_frac=0.5)
    assert 2 <= z.shape[1] <= x.shape[1]
    np.random.seed(4)
    short = A27.frame_drop(x[:, :2], max_frac=0.99)
    assert short.shape[1] == 2


@needs_oh
def test_dropped_points_follow_real_missing_points_through_the_m3_transforms():
    """A dropped hand ends up exactly where a real missing hand of the same frame does, after shear/rotation/scale."""
    np.random.seed(5)
    x = _clip(t=30, missing_frames=range(0, 30))           # right hand really missing everywhere
    cfg = _m5cfg(hand_drop_p=1.0, hand_drop_both_p=1.0, hand_drop_frac=(1.0, 1.0), time_stretch=0.0)
    y = tr.augment(x, cfg)
    assert torch.allclose(y[:, :, A27.L_HAND], y[:, :, A27.R_HAND[:1]].expand(-1, -1, 10), atol=1e-6)


def test_m5_augment_off_draws_no_random_numbers_and_needs_spot():
    assert not A27.enabled(tr.TrainConfig())
    with pytest.raises(ValueError, match="missing"):
        A27.apply(_clip(), tr.TrainConfig(mirror_p=1.0))
    np.random.seed(6)
    y = A27.apply(_clip(), _m5cfg(mirror_p=1.0, stretch_p=1.0, bottom_crop_p=1.0, hand_drop_p=1.0,
                                  jitter_std=0.01, frame_drop_p=1.0))
    assert y.shape[0] == 2 and y.shape[2] == 27 and torch.isfinite(y).all()


# ------------------------------------------------------------------ two-stage fine-tuning

@needs_oh
@pytest.mark.parametrize("kind", ["full", "dpc"])
def test_two_stage_freezes_backbone_in_stage_one(kind):
    tr.seed_everything(0)
    m = oh.build_model(INCLUDE_STGCN_CFG, 3) if kind == "full" else oh.build_dpc_finetuner(3)
    tr.init_new_head(m, "zero")
    start = {k: v.clone() for k, v in m.state_dict().items()}
    xs = [_clip(t=20, seed=i) + (i % 3) * 0.3 for i in range(9)]
    ys = [i % 3 for i in range(9)]
    seen = {}

    def log(msg):
        if "stage 2" in msg:  # called after stage 1, before stage 2 trains
            sd = m.state_dict()
            seen["body_same"] = all(torch.equal(sd[k], start[k]) for k in sd
                                    if not k.startswith(tr.HEAD_PREFIXES))
            seen["head_moved"] = any(not torch.equal(sd[k], start[k]) for k in sd
                                     if k.startswith(tr.HEAD_PREFIXES) and "num_batches" not in k)
    cfg = tr.TrainConfig(epochs=4, freeze_epochs=2, stage1_lr=1e-2, batch_size=4, log_every=0, augment=False)
    out = tr.train_model(m, xs, ys, kind, cfg, CPU, pretrained=True, log=log)
    assert seen == {"body_same": True, "head_moved": True} and len(out["epoch"]) == 4
    end = m.state_dict()
    assert any(not torch.equal(end[k], start[k]) for k in end if k.startswith(("encoder.", "conv_encoder.")))
    assert all(p.requires_grad for p in m.parameters())


def test_freeze_epoch_count():
    assert tr.n_freeze_epochs(tr.TrainConfig(epochs=200, freeze_frac=0.1)) == 20
    assert tr.n_freeze_epochs(tr.TrainConfig(epochs=200, freeze_epochs=30, freeze_frac=0.1)) == 30
    assert tr.n_freeze_epochs(tr.TrainConfig(epochs=5, freeze_epochs=9)) == 4


@needs_oh
def test_two_stage_is_skipped_from_scratch():
    msgs = []
    m = oh.build_model(INCLUDE_STGCN_CFG, 2)
    cfg = tr.TrainConfig(epochs=2, freeze_epochs=1, batch_size=4, log_every=0, augment=False)
    tr.train_model(m, [_clip(t=12, seed=i) for i in range(4)], [0, 1, 0, 1], "full", cfg, CPU, pretrained=False,
                   log=msgs.append)
    assert any("not pretrained" in s for s in msgs) and not any("stage 1" in s for s in msgs)


# ------------------------------------------------------------------ saved class scores

@needs_oh
def test_run_one_saves_full_logits_matching_predictions(tmp_path):
    rng = np.random.default_rng(0)
    pool = [ds.Example(str(w), str(w), "psl_dictionary", tmp_path / f"{w}.npz", 0, 1, k,
                       x=torch.tensor(rng.normal(size=(2, 20, 27)), dtype=torch.float32) + w, stats={})
            for w in range(4) for k in (1, 2)]
    pool += [ds.Example("1", "1", "psl_dictionary", tmp_path / "1-v2.npz", 0, 1, 1,
                        x=torch.tensor(rng.normal(size=(2, 20, 27)), dtype=torch.float32), stats={}, variant=2)]
    spec = {"kind": "openhands", "config": str(INCLUDE_STGCN_CFG), "ckpt": None}
    cfg = tr.TrainConfig(epochs=1, batch_size=3, augment=False, log_every=0)
    res = tr.run_one("s", spec, 1, 0, pool, "heldout_take", ["0", "1", "2", "3"], cfg, tmp_path, out_dir=tmp_path,
                     device=CPU, log=lambda *_: None, select_kw={"extra_variants": "all_only"})
    assert res["n_test"] == 4                                   # the variant take is never a test clip
    lg = np.load(tmp_path / "s__shots-1__seed-0__logits.npy")
    rec = json.loads((tmp_path / "s__shots-1__seed-0.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(tmp_path / "s__shots-1__seed-0__pred.csv", encoding="utf-8")))
    assert lg.shape == (4, 4) and rec["class_order"] == ["0", "1", "2", "3"] and len(rec["train_clips"]) == 4
    for r, row in zip(rows, lg):
        assert r["top5_pred_word_ids"].split("|")[0] == rec["class_order"][int(np.argmax(row))]


def test_m5_pilot_and_grid_configs_agree_and_load():
    import yaml

    p = yaml.safe_load(open(ROOT / "configs/experiments/m5_pilot.yaml", encoding="utf-8"))
    g = yaml.safe_load(open(ROOT / "configs/experiments/m5_grid.yaml", encoding="utf-8"))
    assert g["train"].get("save_checkpoint") is True and "save_checkpoint" not in p["train"]
    for k in ("data", "loader", "train"):
        dp, dg = dict(p[k]), dict(g[k])
        dp.pop("expect_classes", None), dg.pop("expect_classes", None)
        dg.pop("save_checkpoint", None)
        assert dp == dg, k
    assert set(p["conditions"]) == set(g["conditions"])
    for c, spec in g["conditions"].items():
        spec = dict(spec)
        spec.pop("shots")
        assert spec == p["conditions"][c], c
        tr.TrainConfig(**{**g["train"], **(spec.get("train") or {})})   # every key is a TrainConfig field
    m3 = yaml.safe_load(open(ROOT / "configs/experiments/m3_grid.yaml", encoding="utf-8"))
    assert {k: v for k, v in g["train"].items() if k not in ("epochs", "log_every", "save_checkpoint")} == \
        {k: v for k, v in m3["train"].items() if k not in ("epochs", "log_every")}       # rung A = M3 training
    assert g["loader"] == m3["loader"]


# ------------------------------------------------------------------ ensembles and lesson-of-k

def test_lesson_exact_matches_monte_carlo_and_bounds_bracket_it():
    from rumooz_ml import scores as SC

    rng = np.random.default_rng(0)
    n = 40
    words = [str(i) for i in range(n)]
    sc = rng.normal(size=(n, n)) + 2.5 * np.eye(n)
    for k in (5, 10, 20):
        m = SC.beaten_counts(sc, words, words, words)
        ex = SC.lesson_per_word(m, n, k)
        mc = SC.lesson_monte_carlo(SC.beat_matrix(sc, words, words, words), words, k, n_lessons=20000, seed=1)
        assert abs(ex["top1"].mean() - mc["top1"].mean()) < 0.01 and abs(ex["top3"].mean() - mc["top3"].mean()) < 0.01
    full = SC.lesson_per_word(SC.beaten_counts(sc, words, words, words), n, n)["top1"]
    assert np.allclose(full, SC.correct_at(sc, words, words, 1))          # k = n: ordinary top-1
    top5 = {w: [words[j] for j in np.argsort(-sc[i])[:5]] for i, w in enumerate(words)}
    lo, hi = SC.top5_bounds(top5, words)
    m = SC.beaten_counts(sc, words, words, words)
    assert np.all(lo <= m) and np.all(m <= hi)
    assert SC.p_within(np.array([0]), n, 10, 1)[0] == 1.0 and SC.p_within(np.array([n - 1]), n, 10, 1)[0] == 0.0


def test_aligned_probs_reorders_rows_and_columns():
    from rumooz_ml import scores as SC

    lg = np.array([[2.0, 0.0, 1.0], [0.0, 3.0, 0.0]])
    r1 = {"word_ids": ["a", "b"], "classes": ["a", "b", "c"], "logits": lg}
    r2 = {"word_ids": ["b", "a"], "classes": ["c", "b", "a"], "logits": lg[::-1][:, ::-1].copy()}
    p, w, c = SC.aligned_probs([r1, r2])
    assert np.allclose(p, SC.softmax(lg)) and w == ["a", "b"] and c == ["a", "b", "c"]
    assert list(SC.correct_at(p, w, c, 1)) == [1.0, 1.0]


def test_crop_ablation_differs_from_rung_b_only_in_the_crop_range():
    import yaml

    g = yaml.safe_load(open(ROOT / "configs/experiments/m5_grid.yaml", encoding="utf-8"))
    x = yaml.safe_load(open(ROOT / "configs/experiments/m5_ablation_crop.yaml", encoding="utf-8"))
    for k in ("data", "loader", "train"):
        assert x[k] == g[k], k
    b, bg = dict(g["conditions"]["include_dpc_B"]), dict(x["conditions"]["include_dpc_Bgen"])
    b.pop("shots")
    tb, tg_ = dict(b.pop("train")), dict(bg.pop("train"))
    assert b == bg and tb.pop("bottom_crop_y") == [0.8, 2.2] and tg_.pop("bottom_crop_y") == [1.4, 2.6]
    assert tb == tg_


@needs_oh
@pytest.mark.parametrize("kind", ["openhands", "dpc"])
def test_save_checkpoint_round_trip_and_off_by_default(tmp_path, kind):
    rng = np.random.default_rng(1)
    pool = [ds.Example(str(w), str(w), "psl_dictionary", tmp_path / f"{w}.npz", 0, 1, k,
                       x=torch.tensor(rng.normal(size=(2, 20, 27)), dtype=torch.float32) + w, stats={})
            for w in range(3) for k in (1, 2)]
    spec = {"kind": "openhands", "config": str(INCLUDE_STGCN_CFG), "ckpt": None} if kind == "openhands" else \
        {"kind": "dpc", "ckpt": None}
    off = tr.TrainConfig(epochs=1, batch_size=3, augment=False, log_every=0)
    tr.run_one("off", spec, 1, 0, pool, "heldout_take", ["0", "1", "2"], off, tmp_path, out_dir=tmp_path,
               device=CPU, log=lambda *_: None)
    assert not list(tmp_path.glob("*__model.pt")) and not tr.TrainConfig().save_checkpoint
    on = tr.TrainConfig(epochs=1, batch_size=3, augment=False, log_every=0, save_checkpoint=True)
    tr.run_one("on", spec, 1, 0, pool, "heldout_take", ["0", "1", "2"], on, tmp_path, out_dir=tmp_path,
               device=CPU, log=lambda *_: None, meta={"loader_cfg": {"missing_xy": SPOT}})
    f = tmp_path / "on__shots-1__seed-0__model.pt"
    rec = json.loads((tmp_path / "on__shots-1__seed-0.json").read_text(encoding="utf-8"))
    assert f.exists() and rec["model_file"] == f.name
    model, ik, classes, blob = tr.load_run_model(f, tmp_path)
    assert classes == ["0", "1", "2"] and blob["loader_cfg"] == {"missing_xy": SPOT} and blob["train_cfg"]["save_checkpoint"]
    assert all(v.dtype in (torch.float16, torch.int64) for v in blob["state_dict"].values())
    test = [e for e in pool if f"{e.npz.name}#{e.take}" not in set(rec["train_clips"])]   # the held-out takes
    lg = tr.predict(model, [e.x for e in test], ik, CPU)
    saved = np.load(tmp_path / "on__shots-1__seed-0__logits.npy")
    assert np.allclose(lg.numpy(), saved, atol=0.01)          # fp16 weights: same scores up to rounding


def test_m5_kernel_command_lines_parse():
    sys.path.insert(0, str(ROOT / "scripts"))
    import m5_kaggle_kernels as K

    toks = K.CONFIGS.split()
    assert toks[:2] == ["--tag", "m5"] and "--pilot-config" in toks and "--grid-config" in toks
    assert "--grid-shots" in (ROOT / "scripts" / "kaggle_pipeline.py").read_text(encoding="utf-8")


def test_run_files_skip_extra_test_set_files(tmp_path):
    from rumooz_ml import scores as SC

    for n in ("a_B__shots-2__seed-0.json", "a_B__shots-2__seed-0__pred.csv", "a_B__shots-2__seed-0__hassan.json",
              "a_B__shots-2__seed-0__hassan__pred.csv", "a_B__shots-all__seed-1.json", "data_report.json"):
        (tmp_path / n).write_text("{}")
    assert [f.name for f in SC.run_files(tmp_path)] == ["a_B__shots-2__seed-0.json", "a_B__shots-all__seed-1.json"]
    assert [f.name for f in SC.run_files(tmp_path, "pred")] == ["a_B__shots-2__seed-0__pred.csv"]
