import numpy as np
import pytest

from rumooz_ml import openhands_compat as oh

torch = pytest.importorskip("torch")
pytest.importorskip("omegaconf")
needs_oh = pytest.mark.skipif(not oh.OPENHANDS_DIR.exists(), reason="third_party/OpenHands not cloned")
INCLUDE_STGCN_CFG = oh.OPENHANDS_DIR / "examples" / "configs" / "include" / "st_gcn.yaml"

from rumooz_ml import train as tr  # noqa: E402


# ---------------------------------------------------------------- strict head swap

def _fake_ckpt(tmp_path, sd: dict, name="m.ckpt"):
    p = tmp_path / name
    torch.save({"state_dict": {"model." + k: v for k, v in sd.items()}, "epoch": 1}, p)
    return p


@needs_oh
def test_head_swap_only_classifier_missing(tmp_path):
    src = oh.build_model(INCLUDE_STGCN_CFG, 263)
    ck = _fake_ckpt(tmp_path, src.state_dict())
    m, info = oh.load_pretrained(INCLUDE_STGCN_CFG, ck, num_class=100)
    assert info["missing"] == sorted(oh.FC_HEAD_KEYS) and info["unexpected"] == []
    assert m.decoder.classifier.out_features == 100
    # encoder weights really came from the checkpoint
    k = "encoder.data_bn.running_mean"
    assert torch.equal(m.state_dict()[k], src.state_dict()[k])
    m2, info2 = oh.load_pretrained(INCLUDE_STGCN_CFG, ck)  # same classes: fully strict
    assert info2["missing"] == [] and m2.decoder.classifier.out_features == 263


@needs_oh
def test_head_swap_rejects_extra_or_missing_backbone_keys(tmp_path):
    sd = oh.build_model(INCLUDE_STGCN_CFG, 263).state_dict()
    extra = dict(sd, **{"encoder.something_new": torch.zeros(3)})
    with pytest.raises(oh.StrictLoadError, match="unexpected"):
        oh.load_pretrained(INCLUDE_STGCN_CFG, _fake_ckpt(tmp_path, extra, "a.ckpt"), num_class=100)
    lacking = {k: v for k, v in sd.items() if k != "encoder.data_bn.weight"}
    with pytest.raises(oh.StrictLoadError, match="missing"):
        oh.load_pretrained(INCLUDE_STGCN_CFG, _fake_ckpt(tmp_path, lacking, "b.ckpt"), num_class=100)
    wrong = dict(sd)
    wrong["encoder.data_bn.weight"] = torch.zeros(7)
    with pytest.raises(oh.StrictLoadError, match="shape"):
        oh.load_pretrained(INCLUDE_STGCN_CFG, _fake_ckpt(tmp_path, wrong, "c.ckpt"), num_class=100)


@needs_oh
def test_dpc_raw_and_finetuned_key_bookkeeping(tmp_path):
    src = oh.build_dpc_finetuner(263)
    sd = src.state_dict()
    # include_dpc-like: full finetuner checkpoint
    m, info = oh.load_dpc(_fake_ckpt(tmp_path, sd, "inc.ckpt"), num_class=100)
    assert info["missing"] == sorted(oh.DPC_FC_KEYS)
    # raw_dpc-like: pretrainer = encoder + GRU + network_pred, no final_bn / final_fc
    raw = {k: v for k, v in sd.items() if not k.startswith(("final_bn.", "final_fc."))}
    raw.update({k: torch.zeros(256, 256) if k.endswith("weight") else torch.zeros(256) for k in oh.DPC_PRED_KEYS})
    m, info = oh.load_dpc(_fake_ckpt(tmp_path, raw, "raw.ckpt"), num_class=100)
    assert set(info["missing"]) == oh.DPC_FC_KEYS | oh.DPC_BN_KEYS and info["unexpected"] == []
    assert torch.equal(m.agg.weight_ih_l0, src.agg.weight_ih_l0)
    raw["agg.extra"] = torch.zeros(1)
    with pytest.raises(oh.StrictLoadError):
        oh.load_dpc(_fake_ckpt(tmp_path, raw, "raw2.ckpt"), num_class=100)


@needs_oh
def test_dpc_windows_match_openhands_loop():
    x = torch.randn(2, 37, 27)
    w = oh.to_dpc_windows(x)
    # reference: datasets/isolated/base.py __getitem_pose windowing
    kps = x.permute(1, 2, 0).numpy()
    n = oh.DPC_SEQ_LEN * oh.DPC_NUM_SEQ
    assert n == 100  # the window count that reproduces include_dpc's logged INCLUDE val_acc
    kps = np.concatenate([np.zeros((n - 37, 27, 2)), kps])
    ref = torch.stack([torch.tensor(kps[i:i + 10], dtype=torch.float32) for i in range(0, n, 10)]).permute(0, 3, 1, 2)
    assert torch.equal(w, ref)
    long = torch.randn(2, 130, 27)
    assert torch.equal(oh.to_dpc_windows(long).permute(1, 0, 2, 3).reshape(2, n, 27), long[:, :n])
    assert oh.to_dpc_windows(x, 10, 6).shape == (6, 2, 10, 27)  # upstream example YAML (6 windows) still available


# ---------------------------------------------------------------- training utilities

def test_time_stretch_and_pad():
    x = torch.arange(20, dtype=torch.float32).view(1, 20, 1).repeat(2, 1, 27)
    y = tr.time_stretch(x, 1.5)
    assert y.shape[1] == 30 and set(y[0, :, 0].tolist()) <= set(range(20))  # nearest frames only
    p = tr.pad_to(x, 25)
    assert p.shape[1] == 25 and (p[:, 20:] == 0).all()
    assert tr.pad_to(x, 10).shape[1] == 10


def test_topk_and_subsets_and_aggregate():
    logits = torch.tensor([[3.0, 2, 1], [1, 3, 2], [1, 2, 3], [3, 2, 1]])
    y = [0, 0, 2, 1]
    acc = tr.topk_accuracy(logits, y, ks=(1, 2))
    assert acc["top1"] == pytest.approx(0.5) and acc["top2"] == pytest.approx(0.75)
    m = tr.subset_metrics(logits, y, ["a", "b", "c", "d"], {"clean": {"a", "c"}, "full": {"a", "b", "c"}})
    assert m["top1_clean"] == 1.0 and m["n_test_clean"] == 2 and m["n_test_full"] == 3
    rows = [{"condition": "x", "shots": "1", "seed": s, "top1": t, "top5": 1.0, "n_test": 4,
             "top1_clean": t, "top5_clean": 1.0, "n_test_clean": 2} for s, t in enumerate([0.5, 0.7, 0.9])]
    agg = tr.aggregate(rows, ["clean"])[0]
    assert agg["top1_mean"] == pytest.approx(0.7) and agg["top1_sd"] == pytest.approx(0.2)
    assert agg["top1_clean"] == "70.0 ± 20.0"


@needs_oh
def test_bn_recalibration_gives_exact_population_stats():
    model = oh.build_model(INCLUDE_STGCN_CFG, 5)
    xs = [torch.randn(2, t, 27) * 2 + 1 for t in (20, 33, 41)]
    n = tr.recalibrate_bn(model, xs, "full", "cpu", tr.TrainConfig())
    assert n > 10
    # data_bn sees (N, V*C, T) with channel order v*C + c
    allx = torch.cat([x.permute(2, 0, 1).reshape(54, -1) for x in xs], dim=1)
    assert torch.allclose(model.encoder.data_bn.running_mean, allx.mean(1), atol=1e-4)
    assert torch.allclose(model.encoder.data_bn.running_var, allx.var(1), atol=1e-3)


@needs_oh
def test_build_condition_kinds(tmp_path):
    spec = {"kind": "openhands", "config": str(INCLUDE_STGCN_CFG), "ckpt": None}
    m, kind, info = tr.build_condition(spec, 7, tmp_path)
    assert kind == "full" and info["pretrained"] is False
    assert m(torch.randn(2, 2, 16, 27)).shape == (2, 7)
    m, kind, info = tr.build_condition({"kind": "dpc", "ckpt": None}, 7, tmp_path)
    assert kind == "dpc" and m.eval()(tr.collate([torch.randn(2, 30, 27)], "dpc", "batch_max", 0)).shape == (1, 7)
    with pytest.raises(ValueError):
        tr.build_condition({"kind": "asl_future"}, 7, tmp_path)


@needs_oh
def test_tiny_training_reduces_loss():
    tr.seed_everything(0)
    model = oh.build_model(INCLUDE_STGCN_CFG, 2)
    xs = [torch.randn(2, 24, 27) + (i % 2) * 2 for i in range(8)]
    ys = [i % 2 for i in range(8)]
    cfg = tr.TrainConfig(epochs=15, batch_size=4, augment=False, log_every=0)
    losses = tr.train_model(model, xs, ys, "full", cfg, torch.device("cpu"), pretrained=False, log=lambda *_: None)
    assert np.mean(losses["epoch"][-3:]) < losses["epoch"][0]


@needs_oh
def test_run_one_heldout_take_never_tests_on_training_takes(tmp_path):
    from rumooz_ml.dataset import Example

    rng = np.random.default_rng(0)
    pool = [Example(str(w), str(w), "psl_dictionary", tmp_path / f"{w}.npz", 0, 1, k,
                    x=torch.tensor(rng.normal(size=(2, 20, 27)), dtype=torch.float32) + w,
                    stats={"duplicate_take": w == 2})
            for w in range(3) for k in (1, 2)]
    spec = {"kind": "openhands", "config": str(INCLUDE_STGCN_CFG), "ckpt": None}
    cfg = tr.TrainConfig(epochs=1, batch_size=3, augment=False, log_every=0, bn_recalibrate=False)
    res = tr.run_one("s", spec, 1, 0, pool, "heldout_take", ["0", "1", "2"], cfg, tmp_path, out_dir=tmp_path,
                     device=torch.device("cpu"), log=lambda *_: None)
    assert res["n_train"] == 3 and res["n_test"] == 2              # word 2 (duplicated take) not tested
    import csv as _csv
    rows = list(_csv.DictReader(open(tmp_path / "s__shots-1__seed-0__pred.csv", encoding="utf-8")))
    assert {r["word_id"] for r in rows} == {"0", "1"}


def test_seed_everything_is_reproducible():
    tr.seed_everything(3)
    a = (torch.rand(3), np.random.rand(), __import__("random").random())
    tr.seed_everything(3)
    b = (torch.rand(3), np.random.rand(), __import__("random").random())
    assert torch.equal(a[0], b[0]) and a[1:] == b[1:]
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark


@needs_oh
def test_init_new_head_zero_and_normal():
    m = oh.build_model(INCLUDE_STGCN_CFG, 5)
    tr.init_new_head(m, "zero")
    assert m.decoder.classifier.weight.abs().sum() == 0 and m.decoder.classifier.bias.abs().sum() == 0
    tr.init_new_head(m, "normal:0.01")
    assert 0.002 < float(m.decoder.classifier.weight.std()) < 0.03
    d = oh.build_dpc_finetuner(5)
    tr.init_new_head(d, "zero")
    assert d.final_fc[1].weight.abs().sum() == 0
    before = m.decoder.classifier.weight.clone()
    tr.init_new_head(m, None)
    assert torch.equal(before, m.decoder.classifier.weight)
