"""Stage P (PSL_SENTENCE_PLAN.md, Addendum 23): readers, output list, held-out clips, the P1 model start.
Never loads the big stage-B pack."""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))

from rumooz_ml.psl_sent import p_data as P  # noqa: E402
from rumooz_ml.psl_sent.b_data import ForbiddenClipError  # noqa: E402
from rumooz_ml.psl_sent.b_packing import StreamingPackWriter, resample_raw_25  # noqa: E402

INC = ROOT / P.INCLUDE_DIR
SAMPLE = ROOT / P.GISLR_SAMPLE_DIR
OUTPUTS = ROOT / P.OUTPUTS
L_WR, R_WR, LH_WR, RH_WR, L_SH, R_SH = 15, 16, 33, 54, 11, 12


def side_checks(xy: np.ndarray):
    """Hand blocks on the correct side: where a hand block is found, its wrist lies nearer the pose wrist of the
    same name than the other pose wrist (median over frames), and within one shoulder width of it."""
    sw = np.nanmedian(np.linalg.norm(xy[:, L_SH] - xy[:, R_SH], axis=-1))
    n_checked = 0
    for hw, same, other in ((LH_WR, L_WR, R_WR), (RH_WR, R_WR, L_WR)):
        ok = np.isfinite(xy[:, hw]).all(-1) & np.isfinite(xy[:, same]).all(-1) & np.isfinite(xy[:, other]).all(-1)
        if ok.sum() < 3:
            continue
        d_same = np.median(np.linalg.norm(xy[ok, hw] - xy[ok, same], axis=-1))
        d_other = np.median(np.linalg.norm(xy[ok, hw] - xy[ok, other], axis=-1))
        assert d_same < d_other, (hw, d_same, d_other)
        assert d_same < sw, (hw, d_same, sw)
        n_checked += 1
    return n_checked


def coord_checks(xy: np.ndarray, t_ms, fps):
    """Raw reader output: NaN = missing, nose and shoulders inside the picture (image-normalised, not pixels).
    Stored form (b_packing.resample_raw_25, the model's missing rule: a body point outside the picture is missing,
    e.g. the elbows GISLR's close camera does not see): every found body point inside 0..1, hands > 95 %."""
    assert xy.ndim == 3 and xy.shape[1:] == (75, 2) and xy.dtype == np.float32
    found = np.isfinite(xy).all(-1)
    assert (np.isnan(xy[~found])).all()                  # missing = NaN (both numbers)
    body = xy[:, [0, 11, 12]][found[:, [0, 11, 12]]]     # nose and shoulders: inside the picture
    assert len(body) and (body >= 0).all() and (body <= 1).all()
    x25, _, _, _ = resample_raw_25(xy, None, t_ms, fps)
    f25 = np.isfinite(x25).all(-1)
    b = x25[:, [0, 11, 12, 13, 14, 15, 16]][f25[:, [0, 11, 12, 13, 14, 15, 16]]]
    assert len(b) and (b >= 0).all() and (b <= 1).all()
    h = x25[:, 33:75][f25[:, 33:75]]
    assert len(h) == 0 or ((h >= 0) & (h <= 1)).all(-1).mean() > 0.95
    return found


# ------------------------------------------------------------------ INCLUDE reader
@pytest.mark.skipif(not (INC / "Train_Test_Split" / "train_include.csv").exists(), reason="INCLUDE not on this machine")
def test_include_reader_two_real_pickles():
    rows, skipped = P.read_include_split(INC)
    assert len(rows) == 4284 and sum(r["split"] == 1 for r in rows) == 816
    assert skipped == {"train_include.csv": 7, "test_include.csv": 1}
    checked = 0
    for r in (rows[0], rows[-1]):
        xy = P.include_points(r["pkl"])
        found = coord_checks(xy, None, P.INCLUDE_FPS)
        assert found[:, 11].mean() > 0.9
        checked += side_checks(xy)
        xy25, _, t25, _ = resample_raw_25(xy, None, None, P.INCLUDE_FPS)
        assert len(xy25) == len(xy)                      # 25 a second already
    assert checked >= 2


# ------------------------------------------------------------------ GISLR reader
def synthetic_parquet(path: Path, n_frames=12, missing_left=(3, 4)):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = {"frame": [], "row_id": [], "type": [], "landmark_index": [], "x": [], "y": [], "z": []}
    rng = np.random.default_rng(0)
    for f in range(20, 20 + n_frames):
        for typ, n in (("face", 468), ("left_hand", 21), ("pose", 33), ("right_hand", 21)):
            for i in range(n):
                if typ == "pose":
                    x, y = 0.5, 0.5
                    if i == L_SH:
                        x, y = 0.65, 0.45
                    elif i == R_SH:
                        x, y = 0.35, 0.45
                    elif i == L_WR:
                        x, y = 0.7, 0.8
                    elif i == R_WR:
                        x, y = 0.3, 0.8
                    elif i == 0:
                        x, y = 0.5, 0.3
                elif typ == "left_hand":
                    x, y = 0.7 + 0.01 * rng.random(), 0.8 + 0.01 * rng.random()
                    if f - 20 in missing_left:
                        x, y = np.nan, np.nan
                elif typ == "right_hand":
                    x, y = 0.3 + 0.01 * rng.random(), 0.8 + 0.01 * rng.random()
                else:
                    x, y = 0.5, 0.3
                rows["frame"].append(f)
                rows["row_id"].append(f"{f}-{typ}-{i}")
                rows["type"].append(typ)
                rows["landmark_index"].append(i)
                rows["x"].append(x)
                rows["y"].append(y)
                rows["z"].append(0.0)
    pq.write_table(pa.table(rows), str(path))


def gislr_files(tmp_path) -> list[Path]:
    real = sorted(SAMPLE.rglob("*.parquet"))[:2] if SAMPLE.exists() else []
    if real:
        return real
    p = tmp_path / "synthetic.parquet"
    synthetic_parquet(p)
    return [p]


def test_gislr_reader(tmp_path):
    pytest.importorskip("pyarrow")
    for f in gislr_files(tmp_path):
        xy, t_ms = P.gislr_points(f)
        found = coord_checks(xy, t_ms, P.GISLR_FPS)
        assert len(t_ms) == len(xy) and t_ms[0] == 0 and (np.diff(t_ms) > 0).all()
        assert found[:, 11].mean() > 0.9
        side_checks(xy)
    p = tmp_path / "s.parquet"
    synthetic_parquet(p, missing_left=(3, 4))
    xy, t_ms = P.gislr_points(p)
    assert xy.shape == (12, 75, 2)
    assert np.isnan(xy[3, 33:54]).all() and np.isfinite(xy[2, 33:54]).all()
    assert abs(t_ms[1] - 1000 / P.GISLR_FPS) < 1e-6
    assert side_checks(xy) == 2


# ------------------------------------------------------------------ outputs
def test_output_list():
    cfg = json.loads(OUTPUTS.read_text(encoding="utf-8"))
    t = cfg["tokens"]
    assert len(t) == P.N_OUTPUTS == 512 and len(set(t)) == len(t)
    assert P.check_outputs(t) == []
    assert t[:2] == ["asl:TV", "asl:after"] and t[250] == "isl:actor"
    assert cfg["gislr_held_out_participants"] == P.held_out_participants(cfg["gislr_participant_clips"])
    if (ROOT / P.GISLR_TRAIN_CSV_LOCAL).exists() and (INC / "Train_Test_Split").exists():
        again = P.make_outputs_config(ROOT / P.GISLR_TRAIN_CSV_LOCAL, INC)
        assert again["tokens"] == t and again["gislr_held_out_participants"] == cfg["gislr_held_out_participants"]


def test_held_out_rule():
    assert P.held_out_participants({"7": 5, "3": 5, "10": 1, "2": 9}, 3) == ["10", "3", "7"]


# ------------------------------------------------------------------ held-out clips never drawn
def clip_xy(n=20, shift=0.0):
    xy = np.full((n, 75, 2), np.nan, np.float32)
    xy[:, 0] = (0.5 + shift, 0.3)
    xy[:, 11], xy[:, 12] = (0.6 + shift, 0.45), (0.4 + shift, 0.45)
    xy[:, 13], xy[:, 14] = (0.65 + shift, 0.6), (0.35 + shift, 0.6)
    xy[:, 15], xy[:, 16] = (0.66 + shift, 0.75), (0.34 + shift, 0.75)
    xy[:, 33:54] = (0.66 + shift, 0.76)
    xy[:, 54:75] = (0.34 + shift, 0.76)
    xy[:, 33:54, 0] += np.linspace(0, 0.05, 21)
    xy[:, 54:75, 0] -= np.linspace(0, 0.05, 21)
    return xy


def small_pack(path: Path, clips: list[dict]):
    w = StreamingPackWriter(path, path.with_name(path.stem + "_work"))
    for c in clips:
        xy25, _, t25, _ = resample_raw_25(c["xy"], None, None, 25.0)
        w.add(xy25, None, t25, key=c["key"], signer=c["signer"], gloss=c["token"], src_path=c["key"], fps=25.0,
              width=480, height=640, sign_start=0, sign_end=len(xy25) - 1, segment_ok=False, source=c["source"],
              label="", lemma=c["token"], group=f"{c['source']}:x", repetition=0, flags=c["flags"], file_start=0,
              file_end=len(xy25) - 1, src_sha256="0")
    w.close({"stage": "P", "test": True})


def test_held_out_never_drawn(tmp_path, monkeypatch):
    from rumooz_ml.psl_sent import k_data
    tokens = ["asl:a", "asl:b", "isl:c", "isl:d"]
    held_parts = ["p1"]
    g, i = [], []
    for k, (part, tok) in enumerate([(p, t) for p in ("p1", "p2", "p3") for t in ("asl:a", "asl:b")] * 2):
        g.append({"key": f"gislr/{part}/{k}", "signer": part, "token": tok, "source": "gislr", "flags": "whole_clip",
                  "xy": clip_xy(15 + k % 5, 0.01 * (k % 3))})
    for k in range(12):
        tok = "isl:c" if k % 2 else "isl:d"
        flag = "official_test" if k % 3 == 0 else "official_train"
        i.append({"key": f"include/x/{k}", "signer": "include", "token": tok, "source": "include",
                  "flags": f"whole_clip;{flag}", "xy": clip_xy(18 + k % 4)})
    pg, pi = tmp_path / "g.npz", tmp_path / "i.npz"
    small_pack(pg, g)
    small_pack(pi, i)
    rows = P.pack_rows([pg, pi])
    assert P.check_rows(rows, tokens) == []
    why = P.held_out(rows, held_parts)
    want = {c["key"] for c in g if c["signer"] in held_parts} | {c["key"] for c in i if "official_test" in c["flags"]}
    assert set(why) == want and len(want) == 4 + 4
    by_tok, cnt = P.load_training_clips([pg, pi], rows, why, log_every=0)
    loaded = {c.key for cl in by_tok.values() for c in cl}
    assert not loaded & set(why) and len(loaded) == len(rows) - len(why)
    # the guarded pack refuses a held-out key outright
    from rumooz_ml.psl_sent.b_data import BGuard
    from rumooz_ml.psl_sent.pack import PointsPack
    with pytest.raises(ForbiddenClipError):
        PointsPack(pg, guard=BGuard(set(why), why)).raw(sorted(k for k in why if k.startswith("gislr/"))[0])
    # the example maker never draws one (record every clip handed to compose)
    drawn = []
    real = k_data.compose

    def spy(clips, *a, **kw):
        drawn.extend(c.key for c in clips)
        return real(clips, *a, **kw)

    monkeypatch.setattr(k_data, "compose", spy)
    comp = P.make_pre_composer(by_tok, tokens, 600, 0, set(why))
    kinds = set()
    for n in range(400):
        f, toks, kind, _ = comp.example_counted(n, 0)
        assert f.shape[1] == 191 and len(toks) == 1
        kinds.add(kind)
    assert drawn and not set(drawn) & set(why)
    assert set(drawn) == loaded                          # every training clip is reachable
    assert kinds == {"single", "single+strong"}
    # a held-out clip handed to the composer is refused
    from rumooz_ml.psl_sent.pack import prepare
    bad = prepare(PointsPack(pi).raw(sorted(k for k in why if k.startswith("include/"))[0]))
    with pytest.raises(ForbiddenClipError):
        P.make_pre_composer({"isl:c": [bad]}, tokens, 600, 0, set(why))


# ------------------------------------------------------------------ P1: encoder from P0_pre, new output layer
def test_psl_init_model(tmp_path):
    torch = pytest.importorskip("torch")
    import d_train_run as D
    import p_train_run as PT
    from rumooz_ml.psl_sent.model import SignCTC
    n_psl = len(json.loads((ROOT / "configs/psl_sent/d_vocab.json").read_text(encoding="utf-8"))["tokens"])
    assert n_psl == 6420
    torch.manual_seed(5)
    pre = SignCTC(512, **PT.SMOKE_KW)
    init = tmp_path / "model.pt"
    torch.save({"state_dict": pre.state_dict(), "tokens": [f"t{k}" for k in range(512)],
                "settings": {"stage": "P0", "name": "P0_pre"}, "model_kwargs": {"n_signs": 512, **PT.SMOKE_KW}}, init)
    info = PT.check_init(init, smoke=True)
    assert info["encoder_tensors"] > 0 and "ctc_head.weight" in info["not_loaded"]
    with pytest.raises(PT.RefusedError):
        PT.check_init(init, smoke=False)                  # the full model cannot start from the 2-layer one
    record = {}
    saved = D.new_model
    try:
        PT.install_init(D, init, record)
        torch.manual_seed(0)
        m = D.new_model(Namespace(smoke_model=True), n_psl)
        torch.manual_seed(0)
        plain = PT.B.new_model(Namespace(smoke_model=True), n_psl)
    finally:
        D.new_model = saved
    for k, v in pre.encoder.state_dict().items():
        assert torch.equal(m.encoder.state_dict()[k], v), k
    assert tuple(m.ctc_head.weight.shape) == (n_psl + 1, 32) and record["output_layer"] == [n_psl + 1, 32]
    # the new output layer is the one D1 would have drawn at that point of the random stream
    assert torch.equal(m.ctc_head.weight, plain.ctc_head.weight) and torch.equal(m.ctc_head.bias, plain.ctc_head.bias)
    assert not torch.equal(m.encoder.inp.weight, plain.encoder.inp.weight)
