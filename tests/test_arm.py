"""Arm-position augmentation plan (docs/ml/ARM_AUG_PLAN.md): the offsets (vectors, draws, ranges), the shifted copies
(only the two pose elbows move, exactly as the phone-gap diagnostic's elbow step), the lists (dup / arm_sym / arm_pak
add the same clips; no test clip or copy of one in training; exact counts), the PakSign cut list (rule R1), the grid
(= the person205 grid apart from the allowed keys), the scorer scripts/arm_stats.py on SYNTHETIC grids only (no model
is run on any test set here), the freeze guards and the Kaggle builders (folders only, nothing uploaded)."""
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import arm_common as ac  # noqa: E402
import gap_common as gc  # noqa: E402
import gap_transforms as gt  # noqa: E402
import rep_common as rc  # noqa: E402

LM = ROOT / "data" / "landmarks"
LISTS = [ac.ARMS["arm_sym"][2], ac.ARMS["arm_pak"][2], ac.ARMS["dup3"][2], ac.ARMS["arm_sym3"][2], ac.OFFSETS_CSV,
         *[ac.TEST_SETS[t][0] for t in ("paksign_cut", "hfad_elb", "hassan_elb", "p205_elb")]]
HAVE_LISTS = all((ROOT / p).is_file() for p in LISTS)
HAVE_DATA = HAVE_LISTS and all((LM / p).is_file() for p in ac.data_files_used()) and (LM / "paksign").is_dir()
needs_lists = pytest.mark.skipif(not HAVE_LISTS, reason="lists not built yet (scripts/arm_make_sets.py)")
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="landmarks / aug_arm files not present")
GRID = yaml.safe_load(ac.GRID_YAML.read_text(encoding="utf-8"))
REP = yaml.safe_load(ac.REP_GRID_YAML.read_text(encoding="utf-8"))


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# --------------------------------------------------------------------- offsets

def test_pak_vector_is_paksign_minus_dictionary_from_the_frozen_params():
    P = ac.load_params()
    v = ac.pak_vector(P)
    m = P["set_medians"]
    assert v["dom"] == pytest.approx((m["paksign"]["elbow_dom_rest_out"] - m["dictionary"]["elbow_dom_rest_out"],
                                      m["paksign"]["elbow_dom_rest_down"] - m["dictionary"]["elbow_dom_rest_down"]))
    assert v["dom"] == pytest.approx((0.06602, -0.20222), abs=1e-5)            # params.json lines 4887-4888, 5055-5056
    assert v["non"] == pytest.approx((0.16224, -0.24295), abs=1e-5)            # params.json lines 4891-4892, 5059-5060


def test_draws_are_reproducible_and_in_range():
    vec = ac.pak_vector()
    sym = [ac.draw_offset("arm_sym", str(w))[0] for w in range(1, 2001)]
    assert ac.draw_offset("arm_sym", "162") == ac.draw_offset("arm_sym", "162")
    u = np.array([[o["dom"][0], o["dom"][1]] for o in sym])
    assert (np.abs(u) <= ac.SYM_RANGE).all() and abs(u.mean()) < 0.02            # symmetric around zero
    assert all(o["dom"] == o["non"] for o in sym)                               # one posture draw moves both elbows
    for w in range(1, 500):
        off, d = ac.draw_offset("arm_pak", str(w), vec)
        assert 0 <= d["a"] <= ac.PAK_MAX
        for r in ac.ROLES:
            assert off[r] == pytest.approx((d["a"] * vec[r][0], d["a"] * vec[r][1]))
    assert ac.draw_offset("arm_sym", "162")[1]["a"] != ac.draw_offset("arm_pak", "162")[1]["a"]
    c = [ac.draw_offset("arm_sym", "162", vec, k)[0]["dom"] for k in (1, 2, 3)]       # arm_sym3: own draw per copy
    assert len(set(c)) == 3 and ac.draw_offset("arm_sym", "162", vec, 1) == ac.draw_offset("arm_sym", "162")
    assert ac.draw_offset("arm_sym", "162", vec, 2) == ac.draw_offset("arm_sym", "162", vec, 2)


# --------------------------------------------------------------------- lists

@needs_lists
def test_dup_sym_and_pak_add_the_same_clips():
    dup = rc.read_rows(ac.ARMS["dup"][2])
    for arm, kind in ac.SHIFTED.items():
        rows = rc.read_rows(ac.ARMS[arm][2])
        assert len(rows) == len(dup) == 100
        for a, b in zip(rows, dup):
            assert (a["word_id"], a["start_frame"], a["end_frame"], a["signer"]) == \
                (b["word_id"], b["start_frame"], b["end_frame"], b["signer"])
            assert a["npz_path"] == f"aug_arm/{kind}/{b['npz_path']}"
    assert [len(ac.expected_train(a)) for a in ac.ARMS] == [191, 291, 291, 291, 491, 491]
    d3, s3 = rc.read_rows(ac.ARMS["dup3"][2]), rc.read_rows(ac.ARMS["arm_sym3"][2])
    assert len(d3) == len(s3) == 300
    for k, kind in enumerate(("sym", "sym2", "sym3")):                   # three blocks of the same 100 clips
        for a, b, c in zip(d3[100 * k:100 * (k + 1)], s3[100 * k:100 * (k + 1)], dup):
            assert (a["word_id"], a["start_frame"], a["end_frame"], a["npz_path"]) == \
                (c["word_id"], c["start_frame"], c["end_frame"], c["npz_path"])
            assert (b["word_id"], b["start_frame"], b["end_frame"]) == (c["word_id"], c["start_frame"], c["end_frame"])
            assert b["npz_path"] == f"aug_arm/{kind}/{c['npz_path']}"
    assert s3[:100] == rc.read_rows(ac.ARMS["arm_sym"][2])               # nested doses: copy 1 = arm_sym's copy
    takes = {(r["npz_path"], r["start_frame"], r["end_frame"]) for r in ac.dictionary_takes()}
    assert all((r["npz_path"], r["start_frame"], r["end_frame"]) in takes for r in dup)   # copies of TRAINING takes


@needs_lists
def test_no_test_clip_or_copy_of_one_in_training_and_exact_counts():
    tp = ac.test_paths()
    assert {t: len(p) for t, p in tp.items()} == ac.EXPECTED_N
    every = {p for ps in tp.values() for p in ps}
    sources = {ac.source_of(p) if p.startswith("aug_arm/") else p for p in every}
    for arm in ac.ARMS:
        exp = ac.expected_train(arm)
        src = {ac.source_of(p) if p.startswith("aug_arm/") else p for p in exp}
        assert not set(exp) & every and not src & sources, arm
        assert all(p.startswith(("psl_dictionary/", "aug_arm/sym/psl_dictionary/", "aug_arm/sym2/psl_dictionary/",
                                 "aug_arm/sym3/psl_dictionary/", "aug_arm/pak/psl_dictionary/")) for p in exp), arm
    for t, base in ac.ELB.items():
        assert [ac.source_of(p) for p in tp[t]] == tp[base]
        assert all(p.startswith("aug_arm/elb/") for p in tp[t])
    assert [r["npz_path"] for r in ac.test_rows("paksign_cut")] == tp["paksign"]
    _script("arm_stats").check_lists()                                     # the scorer's own guard passes


@needs_lists
def test_scorer_list_guard_refuses_a_leak(monkeypatch):
    st = _script("arm_stats")
    real = ac.list_paths
    monkeypatch.setattr(ac, "list_paths", lambda a: real(a) + (["hfad/pk-hfad-1_1.npz"] if a == "arm_sym" else []))
    with pytest.raises(SystemExit, match="test clips"):
        st.check_lists()
    monkeypatch.setattr(ac, "list_paths", lambda a: real(a) + (["aug_arm/elb/hfad/pk-hfad-1_1.npz"] if a == "dup" else []))
    with pytest.raises(SystemExit, match="test clips"):
        st.check_lists()


@needs_lists
def test_offsets_csv_records_every_copy():
    rows = rc.read_rows(ac.OFFSETS_CSV)
    assert {r["npz_path"] for r in rows} == set(ac.data_files_used()) and len(rows) == 641
    vec = ac.pak_vector()
    for r in rows:
        if r["kind"] == "train":
            off, d = ac.draw_offset(r["set"], r["word_id"], vec, int(r["copy"]))
            seed = [ac.ARM_SEED, ac.ARM_CODE[r["set"]], int(r["word_id"])] + ([int(r["copy"])] if int(r["copy"]) > 1 else [])
            assert r["seed"].split() == [str(x) for x in seed]
            assert float(r["dom_out"]) == pytest.approx(off["dom"][0], abs=1e-6)
            assert float(r["non_down"]) == pytest.approx(off["non"][1], abs=1e-6)
            assert float(r["draw_a"]) == pytest.approx(d["a"], abs=1e-6)
        else:
            e = ac.load_params()["forward"]["elbow"][ac.ELB[r["set"]]]
            assert (float(r["dom_out"]), float(r["dom_down"]), float(r["non_out"]), float(r["non_down"])) == \
                pytest.approx((*e["dom"], *e["non"]), abs=1e-6)


# --------------------------------------------------------------------- the shifted files

@needs_data
def test_only_the_two_pose_elbows_move():
    rows = rc.read_rows(ac.OFFSETS_CSV)
    for r in rows:
        with np.load(LM / r["src_npz"]) as a, np.load(LM / r["npz_path"]) as b:
            assert set(a.files) == set(b.files)
            for k in a.files:
                if k != "lm":
                    assert np.array_equal(a[k], b[k]), (r["npz_path"], k)
            la, lb = a["lm"], b["lm"]
        assert la.dtype == lb.dtype == np.float16 and la.shape == lb.shape
        assert np.isnan(lb[:, 75:]).all()                                       # face rows stripped, as on Kaggle
        keep = np.ones((75, 3), bool)
        keep[[13, 14], :2] = False
        assert np.array_equal(la[:, :75][:, keep], lb[:, :75][:, keep], equal_nan=True), r["npz_path"]
        d = lb[:, [13, 14], :2].astype(np.float64) - la[:, [13, 14], :2].astype(np.float64)
        want = np.array([[float(r["dx_left"]), float(r["dy_left"])], [float(r["dx_right"]), float(r["dy_right"])]])
        assert np.array_equal(np.isnan(d), np.isnan(la[:, [13, 14], :2]))
        assert np.nanmax(np.abs(d - want[None])) < 1.1e-3                      # constant delta up to float16 storage


@needs_data
def test_copies_equal_the_diagnostic_elbow_step():
    """Each copy = gap_transforms.shift_elbows applied to the clip's frames (float16 storage only); elbow test copies =
    the diagnostic's own forward variant "elbow" (gap_common.apply_forward)."""
    P = ac.load_params()
    rows = rc.read_rows(ac.OFFSETS_CSV)
    for r in rows[::7]:
        base = "dictionary" if r["kind"] == "train" else ac.ELB[r["set"]]
        src = "psl_dictionary" if base == "dictionary" else rc.TEST_SETS[base][2]
        row = {"npz_path": r["src_npz"], "start_frame": r["start_frame"], "end_frame": r["end_frame"]}
        c = gc.load_raw(row, "dict3" if base == "dictionary" else base, LM)
        assert gc.source("dict3") == src or base != "dictionary"
        off = {"dom": (float(r["dom_out"]), float(r["dom_down"])), "non": (float(r["non_out"]), float(r["non_down"]))}
        want = gt.shift_elbows(c, off["dom"], off["non"])["xy"]
        got = gc.load_raw(dict(row, npz_path=r["npz_path"]), "dict3" if base == "dictionary" else base, LM)["xy"]
        assert np.array_equal(np.isnan(want), np.isnan(got))
        assert np.nanmax(np.abs(want - got)) < 1.1e-3, r["npz_path"]
        assert gt.dominant(c) == r["dominant"]
        if r["kind"] == "test":
            fp = gc.forward_params(P, base)
            ref = gc.apply_forward(c, ("f",), fp, np.random.default_rng(0))["xy"]
            assert np.nanmax(np.abs(ref - got)) < 1.1e-3
    # the elbows really move toward PakSign's position in the elbow sets (rest elbows higher: smaller "down")
    c = gc.load_raw(rc.test_rows("hfad")[0], "hfad", LM)
    e = gc.load_raw(ac.test_rows("hfad_elb")[0], "hfad", LM)
    side = gt.role_hand(c, "dom")
    assert gt.elbow_offset(e, side)[1] < gt.elbow_offset(c, side)[1]


@needs_data
def test_paksign_cut_is_rule_r1_and_keeps_every_clip():
    P = ac.load_params()
    rows = rc.test_rows("paksign")
    cut = ac.test_rows("paksign_cut")
    assert len(cut) == 273
    refs = gc.pak_rest_refs(rows, LM)
    for r, k in zip(rows, cut):
        assert (k["word_id"], k["signer"], k["npz_path"]) == (r["word_id"], r["signer"], r["npz_path"])
        c = gc.load_raw(r, "paksign", LM)
        _, tr = gt.trim_to_sign(c, refs[r["signer"]], P["reverse"]["min_keep"])
        assert (int(k["start_frame"]), int(k["end_frame"])) == (tr["start"], tr["end"])
        assert 0 <= tr["start"] <= tr["end"] < len(c["xy"])


# --------------------------------------------------------------------- grid

def test_grid_is_the_person205_grid_apart_from_the_allowed_keys():
    g, r = json.loads(json.dumps(GRID)), json.loads(json.dumps(REP))
    assert g["name"] == "arm_grid" and g["paths"].pop("out_dir") == "results/arm_grid"
    r["paths"].pop("out_dir")
    for k in set(g) | set(r):
        if k not in ("name", "conditions", "eval"):
            assert g[k] == r[k], k
    assert {k: v for k, v in g["eval"].items() if k != "extra_test_sets"} == \
        {k: v for k, v in r["eval"].items() if k != "extra_test_sets"}
    assert list(g["conditions"]) == list(ac.ARMS) and g["seeds"] == list(ac.SEEDS)
    for a in ac.REPRO_ARMS:                                            # the person205 conditions, unchanged
        assert g["conditions"][a] == r["conditions"][a], a
    base = {k: v for k, v in r["conditions"]["ctrl"].items()}
    for a, (shots, name, path) in ac.ARMS.items():
        c = dict(g["conditions"][a])
        x = c.pop("extra_train", None)
        assert c == base and shots == 2, a
        if name is None:
            assert x is None
        else:
            assert x == {"name": name, "kind": "pairs_csv", "pairs_csv": path, "source": "psl_dictionary",
                         "signer_id": "dictionary"}, a
    assert _script("arm_stats").grid_problems() == []


def test_grid_test_sets_are_the_plans():
    xs = GRID["eval"]["extra_test_sets"]
    assert xs[:2] == REP["eval"]["extra_test_sets"][:2]                # paksign, hassan exactly as before
    assert {x["name"]: x for x in xs}["p205"] == {x["name"]: x for x in REP["eval"]["extra_test_sets"]}["p205"]
    assert sorted(x["name"] for x in xs) == sorted(ac.TESTS[1:]) and len(xs) == 7
    for x in xs:
        assert (x["pairs_csv"], x.get("subsets_json"), x["source"], x["signer_id"]) == ac.TEST_SETS[x["name"]][:4]
    assert ac.TEST_SETS["hfad"][0] == GRID["paths"]["pairs_csv"]


def test_grid_never_trains_on_paksign():
    rest = {k: v for k, v in GRID.items() if k != "eval"}
    assert "paksign" not in json.dumps(rest).lower()
    if HAVE_LISTS:
        for a in ac.ARMS:
            assert not any("paksign" in p for p in ac.expected_train(a)), a
    sys.path.insert(0, str(ROOT / "tests"))
    pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from test_fdmse import test_no_config_anywhere_trains_on_paksign

    test_no_config_anywhere_trains_on_paksign()


# --------------------------------------------------------------------- scorer on SYNTHETIC grids

def _fake_landmarks(root: Path) -> Path:
    for a in ac.ARMS:
        for p in ac.list_paths(a):
            f = root / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"x" * (len(f.name) + 7))
    return root


_H = {}


def _hashes(st):
    if not _H:
        _H["v"] = (st.test_hash_candidates(), sorted(st.rs.data_hash_candidates()))
    return _H["v"]


def _fake_grid(d: Path, st, lm: Path, eff=None, cost=None, noise=0.3, commit="abc1234"):
    """24 synthetic runs: logits = shared noise (per seed and clip set; twins share it) + run noise + 1 + eff[(arm,
    test)] on the true class, minus cost[arm] on the three elbow sets."""
    eff, cost = eff or {}, cost or {}
    d.mkdir(parents=True, exist_ok=True)
    classes = [r["word_id"] for r in rc.read_rows("configs/test_pairs_100.csv")]
    cid = {c: i for i, c in enumerate(classes)}
    rows = {t: ac.test_rows(t) for t in ac.TESTS}
    hashes = {a: sorted(st.list_hashes(a, lm, d / "none.json"))[0] for a in ac.ARMS if ac.ARMS[a][1]}
    ts, dh = _hashes(st)
    xt = {t: {"n_clips": ac.EXPECTED_N[t], "hash": sorted(ts[t])[0]} for t in ac.TESTS[1:]}
    for ai, arm in enumerate(ac.ARMS):
        for s in ac.SEEDS:
            stem = ac.stem(arm, s)
            exp = ac.expected_train(arm)
            rec = {"condition": arm, "shots": "2", "seed": s, "spec": {"ckpt": "joint_stgcn/joint_stgcn.ckpt"},
                   "class_order": classes, "train_clips": [f"{Path(p).name}#1" for p in exp], "n_train": len(exp),
                   "train_cfg": {"epochs": 200}, "loader_cfg": {"x": 1}, "select_kw": {"d": True}, "data_hash": dh[0],
                   "git_commit": commit, "extra_test_sets": xt}
            if ac.ARMS[arm][1]:
                rec.update(extra_train_name=ac.ARMS[arm][1], n_train_main=len(ac.dictionary_takes()),
                           n_extra_train=len(ac.list_paths(arm)), extra_train_hash=hashes[arm])
            for ti, t in enumerate(ac.TESTS):
                bi = ac.TESTS.index(ac.TWINS.get(t, t))
                base = np.random.default_rng(100 * s + bi).normal(size=(len(rows[t]), 100))
                lg = base + noise * np.random.default_rng(1000 + 100 * s + 10 * ti + ai).normal(size=base.shape)
                for i, r in enumerate(rows[t]):
                    lg[i, cid[r["word_id"]]] += 1.0 + eff.get((arm, t), 0.0) - (cost.get(arm, 0.0) if t in ac.ELB else 0)
                lg = lg.astype(np.float32)
                np.save(d / f"{stem}{ac.SUFFIX[t]}__logits.npy", lg)
                y = np.array([cid[r["word_id"]] for r in rows[t]])
                rank = (lg > lg[np.arange(len(y)), y][:, None]).sum(1) + 1
                pre = "" if t == "hfad" else f"_{t}"
                rec.update({f"top1{pre}": float((rank == 1).mean()), f"top5{pre}": float((rank <= 5).mean()),
                            f"n_test{pre}": len(y)})
                with open(d / f"{stem}{ac.SUFFIX[t]}__pred.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if t == "hfad":
                        w.writerow(["word_id", "label", "npz", "correct_top1", "top5_pred_word_ids"])
                        for r in rows[t]:
                            w.writerow([r["word_id"], r["english_label"], Path(r["npz_path"]).name, 0, ""])
                    else:
                        w.writerow(["word_id", "label", "npz", "start_frame", "end_frame", "correct_top1",
                                    "top5_pred_word_ids"])
                        for r in rows[t]:
                            w.writerow([r["word_id"], r["english_label"], Path(r["npz_path"]).name,
                                        r.get("start_frame") or "", r.get("end_frame") or "", 0, ""])
            (d / f"{stem}.json").write_text(json.dumps(rec), encoding="utf-8")
    return d


def _fake_ref(grid: Path, ref: Path) -> Path:
    ref.mkdir(parents=True, exist_ok=True)
    for a in ac.REPRO_ARMS:
        for s in ac.SEEDS:
            stem = ac.stem(a, s)
            for x in (".json", *[f"{ac.SUFFIX[t]}__{k}" for t in ac.REF_TESTS for k in ("pred.csv", "logits.npy")]):
                shutil.copy2(grid / f"{stem}{x}", ref / f"{stem}{x}")
    return ref


HELPED = dict(eff={("arm_sym3", "paksign"): 1.5, ("arm_sym3", "paksign_cut"): 1.5, ("arm_pak", "paksign"): 1.5,
                   ("arm_pak", "paksign_cut"): 1.5},
              cost={"ctrl": 1.0, "dup": 1.0, "dup3": 1.0, "arm_sym": 0.6, "arm_pak": 0.0, "arm_sym3": 0.0})


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    if not HAVE_LISTS:
        pytest.skip("lists not built yet")
    st = _script("arm_stats")
    tmp = tmp_path_factory.mktemp("arm")
    lm = _fake_landmarks(tmp / "lm")
    grid = _fake_grid(tmp / "helped", st, lm, **HELPED)
    return SimpleNamespace(st=st, tmp=tmp, lm=lm, grid=grid, ref=_fake_ref(grid, tmp / "ref"))


def _run(fake, grid, out, ref=None):
    return fake.st.run(grid, out, ref_grid=ref or fake.ref, check_freeze=False, lm_root=fake.lm,
                       kaggle_manifest=fake.tmp / "none.json")


def _grid(fake, name, **kw):
    g = _fake_grid(fake.tmp / name, fake.st, fake.lm, **kw)
    return g, _fake_ref(g, fake.tmp / f"ref_{name}")


def test_scorer_helped_reduced_and_the_role_rule(fake):
    res = _run(fake, fake.grid, fake.tmp / "out")
    assert res["reproduction"] == "exact"
    assert res["q0"] == "REDUCED" and res["q1"] == "HELPED" and res["q2"] == "HELPED" and res["role"] == "joins"
    assert res["dose_reading"] == "dose-response consistent" and res["q1_low"] is None    # low dose: no verdict
    assert res["q0_detail"]["arm"] == "arm_sym3" and res["q0_detail"]["base"] == "dup3"
    assert res["q0_low"]["arm"] == "arm_sym" and res["q0_low"]["D"]["d"] < res["q0_detail"]["D"]["d"]
    assert res["q1_contrast"]["a"] == "arm_sym3" and res["q1_contrast"]["b"] == "dup3"
    assert res["q1_low_contrast"]["a"] == "arm_sym" and res["q2_contrast"]["a"] == "arm_pak"
    q = res["q0_detail"]
    assert q["cost_base"]["d"] > 0 and abs(q["cost_arm"]["d"]) < q["cost_base"]["d"] / 3
    assert q["D"]["floor"] == ac.Q0_FLOOR and q["D"]["se"] ** 2 >= q["D"]["se_boot"] ** 2 + ac.Q0_FLOOR / 6 - 1e-12
    assert res["q1_contrast"]["tests"] == ["paksign"] and res["q1_contrast"]["floor"] == ac.Q1_FLOOR == 0.00077
    assert res["q2_contrast"]["floor"] == res["q1_low_contrast"]["floor"] == ac.Q1_FLOOR
    c = res["q1_contrast"]                                             # the floor enters the SE
    assert c["se"] ** 2 >= c["se_boot"] ** 2 + ac.Q1_FLOOR / 6 - 1e-12
    assert res["high_beats_ctrl"] and res["q0_label"] == "" and res["q0_reason"] == ""
    assert res["q1_harm"]["tests"] == list(ac.HARM_SETS)
    assert res["q3"]["arm_sym3"]["reading"] == "no clear effect"
    text = (fake.tmp / "out" / "ARM.md").read_text(encoding="utf-8")
    assert "**Q0: REDUCED**" in text and "**Q1: HELPED**" in text and "joins the product recipe" in text
    assert "**Q1_LOW:" not in text and "Dose reading (descriptive, no test attached): dose-response consistent" in text


def test_scorer_unclear_not_reduced_hurt_and_harm(fake):
    g, ref = _grid(fake, "null")
    res = _run(fake, g, fake.tmp / "o_null", ref)
    assert res["q0"] == "UNCLEAR" and res["q1"] == "UNCLEAR" and res["role"] == "does not join"
    g, ref = _grid(fake, "notred", cost={a: 1.0 for a in ac.ARMS})
    res = _run(fake, g, fake.tmp / "o_notred", ref)
    assert res["q0"] == "NOT REDUCED"
    g, ref = _grid(fake, "hurt", eff={("arm_sym3", "paksign"): -1.5})
    assert _run(fake, g, fake.tmp / "o_hurt", ref)["q1"] == "HURT"
    g, ref = _grid(fake, "lowonly", eff={("arm_sym", "paksign"): 1.5},          # the low dose alone decides nothing
                   cost={"dup": 1.0, "dup3": 1.0, "arm_sym3": 1.0, "arm_sym": 0.0})
    res = _run(fake, g, fake.tmp / "o_low", ref)
    assert res["q1"] == "UNCLEAR" and res["q0"] == "NOT REDUCED" and res["role"] == "does not join"
    assert res["q1_low"] is None and res["q1_low_contrast"]["d"] > 0
    assert res["dose_reading"] == "dose-response not consistent"
    g, ref = _grid(fake, "harm", eff={("arm_sym3", "paksign"): 1.5, ("arm_sym3", "hassan"): -1.5,
                                      ("arm_sym3", "p205"): -1.5})
    res = _run(fake, g, fake.tmp / "o_harm", ref)
    assert res["q1"] == "UNCLEAR" and res["q1_contrast"]["d"] > 0 and res["role"] == "does not join"
    assert "harm on the clean sets" in (fake.tmp / "o_harm" / "ARM.md").read_text(encoding="utf-8")
    g, ref = _grid(fake, "hfadonly", eff={("arm_sym3", "paksign"): 1.5, ("arm_sym3", "hfad"): -1.5})
    assert _run(fake, g, fake.tmp / "o_hfad", ref)["q1"] == "HELPED"          # HFAD is reported, never counted


def test_review_v2_rules_m1_m3(fake):
    """M1: HELPED at the high dose but arm_sym3 - ctrl <= 0 on PakSign -> does not join. M3: no clear cost under dup3
    -> UNCLEAR with its reason (even when D is large); REDUCED with a clear remaining cost -> "partly reduced"."""
    g, ref = _grid(fake, "m1", eff={("dup3", "paksign"): -2.0, ("arm_sym3", "paksign"): -0.5},
                   cost={"dup3": 1.0, "dup": 1.0})
    res = _run(fake, g, fake.tmp / "o_m1", ref)
    assert res["q1"] == "HELPED" and not res["high_beats_ctrl"] and res["role"] == "does not join"
    assert "NOT above 0" in (fake.tmp / "o_m1" / "ARM.md").read_text(encoding="utf-8")
    g, ref = _grid(fake, "m3a", cost={"dup3": 0.0, "arm_sym3": -1.0})        # D large, but no cost to reduce
    res = _run(fake, g, fake.tmp / "o_m3a", ref)
    assert res["q0_detail"]["D"]["d"] > ac.Z * res["q0_detail"]["D"]["se"]
    assert res["q0"] == "UNCLEAR" and res["q0_reason"] == "no clear cost of the elbow shift under dup3"
    assert "**Q0: UNCLEAR (no clear cost of the elbow shift under dup3)**" in \
        (fake.tmp / "o_m3a" / "ARM.md").read_text(encoding="utf-8")
    g, ref = _grid(fake, "m3b", cost={"dup3": 2.0, "arm_sym3": 0.8, "dup": 2.0, "arm_sym": 0.8})
    res = _run(fake, g, fake.tmp / "o_m3b", ref)
    assert res["q0"] == "REDUCED" and res["q0_label"] == "partly reduced"
    assert res["q0_low_description"] == "REDUCED (partly reduced)"
    assert "**Q0: REDUCED (partly reduced)**" in (fake.tmp / "o_m3b" / "ARM.md").read_text(encoding="utf-8")


def test_cutting_paksign_is_read_per_arm(fake):
    g, ref = _grid(fake, "cut", eff={("ctrl", "paksign_cut"): 1.0, ("arm_sym3", "paksign_cut"): -1.0})
    res = _run(fake, g, fake.tmp / "o_cut", ref)
    assert res["q3"]["ctrl"]["reading"] == "cutting helps" and res["q3"]["arm_sym3"]["reading"] == "cutting costs"


def _copy(fake, name):
    d = fake.tmp / name
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(fake.grid, d)
    return d


def _edit(path: Path, **kw):
    r = json.loads(path.read_text(encoding="utf-8"))
    r.update(kw)
    path.write_text(json.dumps(r), encoding="utf-8")


def test_scorer_refuses_wrong_runs_and_files(fake):
    d = _copy(fake, "c1")
    _edit(d / "arm_sym__shots-2__seed-3.json", extra_train_hash="000000000000")
    with pytest.raises(SystemExit, match="extra_train_hash"):
        _run(fake, d, fake.tmp / "o1")
    d = _copy(fake, "c2")
    r = json.loads((d / "arm_pak__shots-2__seed-0.json").read_text())
    r["extra_test_sets"]["paksign_cut"]["n_clips"] = 272
    (d / "arm_pak__shots-2__seed-0.json").write_text(json.dumps(r))
    with pytest.raises(SystemExit, match="272 paksign_cut clips"):
        _run(fake, d, fake.tmp / "o2")
    d = _copy(fake, "c3")
    r = json.loads((d / "dup__shots-2__seed-1.json").read_text())
    r["extra_test_sets"]["hfad_elb"]["hash"] = "ffffffffffff"
    (d / "dup__shots-2__seed-1.json").write_text(json.dumps(r))
    with pytest.raises(SystemExit, match="hfad_elb test-set hash"):
        _run(fake, d, fake.tmp / "o3")
    d = _copy(fake, "c4")
    _edit(d / "ctrl__shots-2__seed-2.json", train_clips=json.loads((d / "ctrl__shots-2__seed-2.json").read_text())
          ["train_clips"][:-1])
    with pytest.raises(SystemExit, match="other than its frozen lists"):
        _run(fake, d, fake.tmp / "o4")
    d = _copy(fake, "c5")                                             # a copied run
    shutil.copy2(d / "arm_sym__shots-2__seed-0__paksign__logits.npy", d / "arm_pak__shots-2__seed-0__paksign__logits.npy")
    with pytest.raises(SystemExit):
        _run(fake, d, fake.tmp / "o5")
    d = _copy(fake, "c6")
    (d / "arm_pak__shots-2__seed-5__p205_elb__pred.csv").unlink()
    with pytest.raises(SystemExit, match="expected files missing"):
        _run(fake, d, fake.tmp / "o6")
    d = _copy(fake, "c7")
    f = d / "dup__shots-2__seed-4__hassan_elb__logits.npy"
    lg = np.load(f)
    lg[2] = np.nan
    np.save(f, lg)
    with pytest.raises(SystemExit, match="non-finite"):
        _run(fake, d, fake.tmp / "o7")
    d = _copy(fake, "c8")                                             # twin files swapped: paksign <-> paksign_cut
    a, b = d / "arm_sym__shots-2__seed-1__paksign_cut__pred.csv", d / "arm_sym__shots-2__seed-1__paksign__pred.csv"
    tmp = a.read_bytes()
    a.write_bytes(b.read_bytes())
    b.write_bytes(tmp)
    with pytest.raises(SystemExit, match="frames"):
        _run(fake, d, fake.tmp / "o8")
    d = _copy(fake, "c9")
    _edit(d / "arm_sym__shots-2__seed-5.json", train_cfg={"epochs": 1})
    with pytest.raises(SystemExit, match="differs from"):
        _run(fake, d, fake.tmp / "o9")


def test_reproduction_exact_approximate_and_stop(fake):
    st = fake.st
    ref = fake.tmp / "ref_ap"
    shutil.copytree(fake.ref, ref)
    f = ref / "dup__shots-2__seed-2__p205__logits.npy"
    lg = np.load(f)
    lg[0, 0] += 1e-3
    np.save(f, lg)
    res = _run(fake, fake.grid, fake.tmp / "o_ap", ref=ref)
    assert res["reproduction"] == "approximate" and 0 < res["reproduction_stats"]["max_abs_diff"] < 0.01
    dirty = _copy(fake, "dirty")
    for p in dirty.glob("*.json"):
        _edit(p, git_commit="abc1234-dirty")
    assert st.reproduction(dirty, ref, frozen={})[0] == "fail"         # not exact and not a clean commit
    ref2 = fake.tmp / "ref_set"
    shutil.copytree(fake.ref, ref2)
    _edit(ref2 / "ctrl__shots-2__seed-1.json", train_cfg={"epochs": 100})
    with pytest.raises(SystemExit, match="reproduction gate failed"):
        _run(fake, fake.grid, fake.tmp / "o_set", ref=ref2)
    assert "STOPPED" in (fake.tmp / "o_set" / "ARM.md").read_text(encoding="utf-8")
    ref3 = fake.tmp / "ref_miss"
    shutil.copytree(fake.ref, ref3)
    (ref3 / "ctrl__shots-2__seed-4__p205__logits.npy").unlink()
    with pytest.raises(SystemExit, match="reproduction gate failed"):
        _run(fake, fake.grid, fake.tmp / "o_miss", ref=ref3)


@needs_lists
@pytest.mark.skipif(not (ac.REF_GRID / "ctrl__shots-2__seed-0.json").is_file(), reason="needs the person205 run")
def test_hash_rules_reproduce_the_real_person205_run():
    """A correct run is not refused: the candidate rules give the person205 run's recorded hassan / paksign / p205
    hashes and data hash (both grids load these test sets identically)."""
    st = _script("arm_stats")
    ts = st.test_hash_candidates()
    for s in (0, 3):
        rec = json.loads((ac.REF_GRID / f"ctrl__shots-2__seed-{s}.json").read_text())
        for t in ("hassan", "paksign", "p205"):
            assert rec["extra_test_sets"][t]["hash"] in ts[t], t
        assert rec["data_hash"] == "8f9ea3ffc3cc" and rec["data_hash"] in st.rs.data_hash_candidates()
        dup = json.loads((ac.REF_GRID / f"dup__shots-2__seed-{s}.json").read_text())
        assert dup["extra_train_hash"] in st.list_hashes("dup")
        assert dup["n_train"] == len(ac.expected_train("dup")) and rec["n_train"] == len(ac.expected_train("ctrl"))


# --------------------------------------------------------------------- freeze guards

def test_section_counts_headings_only_at_the_start_of_a_line():
    assert ac.section("x\n## Addendum 1: freeze\n- a\n## Next\n", "## Addendum 1") == "\n- a"
    assert ac.section("text that mentions ## Addendum 1 in a sentence\n", "## Addendum 1") is None
    assert ac.section("> ## Addendum 8: quoted draft\n", "## Addendum 8") is None
    assert ac.paksign_addendum_ok("## Addendum 7: x\n- y\n## Addendum 8: seventh use\n- `docs/ml/ARM_AUG_PLAN.md`\n")
    assert not ac.paksign_addendum_ok("## Addendum 7: x\n- see ARM_AUG_PLAN\n")
    assert not ac.paksign_addendum_ok("> ## Addendum 8\n> ARM_AUG_PLAN\n")
    assert ac.section(ac.PLAN.read_text(encoding="utf-8"), "## Addendum 1") is None    # the draft is not frozen


def test_check_frozen_refusals(tmp_path):
    root = tmp_path
    (root / "a.txt").write_text("one\n", encoding="utf-8")
    plan, pak = tmp_path / "plan.md", tmp_path / "pak.md"
    pak.write_text("## Addendum 8: seventh use\n- see docs/ml/ARM_AUG_PLAN.md\n", encoding="utf-8")
    body = "# plan\n## 1. x\nmentions ## Addendum 1 inline\n"
    plan.write_text(body, encoding="utf-8")
    core = lambda: ["a.txt"]  # noqa: E731
    git_ok = lambda args: (0, body.encode())  # noqa: E731
    with pytest.raises(SystemExit, match="no Addendum 1"):
        ac.check_frozen(plan, pak, root, git_ok, core)
    good = f"## Addendum 1: freeze\n- `a.txt` sha256 `{rc.text_sha256(root / 'a.txt')}`\n- plan text frozen at commit `abc1234`\n"
    plan.write_text(body + good, encoding="utf-8")
    assert ac.check_frozen(plan, pak, root, git_ok, core)["commit"] == "abc1234"
    with pytest.raises(SystemExit, match="differs from commit"):
        ac.check_frozen(plan, pak, root, lambda args: (0, b"# other\n"), core)
    with pytest.raises(SystemExit, match="does not freeze 1 core"):
        ac.check_frozen(plan, pak, root, git_ok, lambda: ["a.txt", "b.txt"])
    (root / "a.txt").write_text("two\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="changed or missing"):
        ac.check_frozen(plan, pak, root, git_ok, core)
    (root / "a.txt").write_text("one\n", encoding="utf-8")
    pak.write_text("## Addendum 7\n- ARM_AUG_PLAN\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="Addendum 8"):
        ac.check_frozen(plan, pak, root, git_ok, core)
    pak.write_text("## Addendum 8: x\n- ARM_AUG_PLAN\n", encoding="utf-8")
    plan.write_text(body + good + "- ckpt `joint_stgcn` sha256 `" + "a" * 64 + "`\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="console"):
        ac.check_frozen(plan, pak, root, git_ok, core)
    log = tmp_path / "c.log"
    log.write_text("checkpoint joint_stgcn: x (sha256 " + "b" * 16 + "...)\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="frozen"):
        ac.check_frozen(plan, pak, root, git_ok, core, console=log)


def test_real_scorer_refuses_before_the_freeze(tmp_path):
    with pytest.raises(SystemExit, match="no Addendum 1"):
        _script("arm_stats").run(tmp_path, tmp_path / "out")


def test_binary_files_are_frozen_by_raw_bytes(tmp_path):
    """review M4: npz / zip / model files by their real SHA-256; text files with CRLF -> LF."""
    b = b"PK\x03\x04 binary with \r\n inside"
    (tmp_path / "x.npz").write_bytes(b)
    (tmp_path / "x.csv").write_bytes(b"a,b\r\n1,2\r\n")
    assert ac.file_hash(tmp_path / "x.npz") == rc.file_sha256(tmp_path / "x.npz") != rc.text_sha256(tmp_path / "x.npz")
    assert ac.file_hash(tmp_path / "x.csv") == rc.text_sha256(tmp_path / "x.csv") != rc.file_sha256(tmp_path / "x.csv")
    assert ac.bytes_hash("a/x.npz", b) == rc.file_sha256(tmp_path / "x.npz")
    assert ac.bytes_hash("a/x.csv", b"a,b\r\n1,2\r\n") == rc.text_sha256(tmp_path / "x.csv")
    plan, pak = tmp_path / "plan.md", tmp_path / "pak.md"
    pak.write_text("## Addendum 8: x\n- ARM_AUG_PLAN\n", encoding="utf-8")
    body = "# plan\n"
    for h in (rc.text_sha256(tmp_path / "x.npz"), rc.file_sha256(tmp_path / "x.npz")):
        plan.write_text(body + f"## Addendum 1: freeze\n- `x.npz` sha256 `{h}`\n- plan text frozen at commit `abc1234`\n",
                        encoding="utf-8")
        args = (plan, pak, tmp_path, lambda a: (0, body.encode()), lambda: ["x.npz"])
        if h == rc.file_sha256(tmp_path / "x.npz"):
            assert ac.check_frozen(*args)["commit"] == "abc1234"
        else:
            with pytest.raises(SystemExit, match="changed or missing"):
                ac.check_frozen(*args)


@needs_data
@pytest.mark.skipif(not ac.DATA_MANIFEST.is_file(), reason="data staging not built")
def test_scorer_checks_the_data_manifest_by_raw_sha256(tmp_path):
    st = _script("arm_stats")
    assert st.manifest_problems() == []
    rows = list(csv.DictReader(open(ac.DATA_MANIFEST, encoding="utf-8")))
    rows[0]["sha256"] = "0" * 64
    bad = tmp_path / "m.csv"
    with open(bad, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    assert any("raw SHA-256" in x for x in st.manifest_problems(bad))
    assert st.manifest_problems(tmp_path / "none.csv")


@needs_data
def test_make_sets_check_mode_is_read_only_and_clean():
    ms = _script("arm_make_sets")
    files = [LM / p for p in ac.data_files_used()][::50] + [ROOT / ac.OFFSETS_CSV]
    before = [(f.stat().st_mtime_ns, rc.file_sha256(f)) for f in files]
    assert ms.check() == 0
    assert [(f.stat().st_mtime_ns, rc.file_sha256(f)) for f in files] == before


def test_core_files_cover_code_data_and_references():
    core = ac.core_files()
    assert ac.DATA_MANIFEST.relative_to(ac.ROOT).as_posix() in core
    for p in ("scripts/arm_stats.py", "scripts/rep_stats.py", "scripts/gap_transforms.py", "scripts/train_grid.py",
              "rumooz_ml/train.py", "rumooz_ml/dataset.py", "rumooz_ml/extra_train.py", "rumooz_ml/augment27.py",
              "tests/test_arm.py", ac.OFFSETS_CSV, ac.PARAMS_REL, "configs/experiments/arm/arm_grid.yaml",
              "configs/experiments/rep/rep_grid.yaml", "configs/paksign_test.csv", "configs/arm_test_paksign_cut.csv"):
        assert p in core, p
    assert len([p for p in core if "/rep_grid/" in p]) == 2 * 6 * (1 + 2 * len(ac.REF_TESTS))
    if HAVE_LISTS:
        assert sum(p.startswith("data/landmarks/aug_arm/") for p in core) == 641
        assert sum(p.startswith("data/landmarks/paksign/") for p in core) == 273
    assert len(core) == len(set(core))


def test_commit_problems_and_local_guards(tmp_path):
    assert ac.commit_problems("abc1234-dirty", {}) and ac.commit_problems("unknown", {}) and ac.commit_problems("", {})
    assert ac.commit_problems("deadbee", {}, git=lambda a: (1, b""))                  # not a commit of the repository
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    p = "rumooz_ml/train.py"                                                        # rumooz_ml/ is checked too
    assert ac.commit_problems(head, {p: rc.text_sha256(ROOT / p)}) == []
    assert ac.commit_problems(head, {p: "0" * 64})
    (tmp_path / "ARM.md").write_text("x", encoding="utf-8")
    assert any("scored once" in x for x in ac.local_guards(tmp_path, {"files": {}}))


# --------------------------------------------------------------------- Kaggle (folders only, nothing uploaded)

def test_kernel_metadata(tmp_path):
    kk = _script("arm_kaggle_kernels")
    kk.main(["--user", "alifsayali", "--no-data", "--out", str(tmp_path)])
    meta = json.loads((tmp_path / "alifsayali/rumooz-arm-ft/kernel-metadata.json").read_text())
    assert meta["is_private"] and meta["enable_gpu"] and meta["id"] == "alifsayali/rumooz-arm-ft"
    assert meta["dataset_sources"] == ["alifsayali/rumooz-code-arm", "alifsayali/rumooz-psl-landmarks",
                                       "alifsayali/rumooz-paksign-data", "alifsayali/rumooz-rep-data",
                                       "alifsayali/rumooz-arm-data", "alifsayali/rumooz-fdmse-ckpts"]
    code = (tmp_path / "alifsayali/rumooz-arm-ft" / meta["code_file"]).read_text(encoding="utf-8")
    assert "scripts/arm_kaggle_run.py" in code and "configs/experiments/arm/arm_grid.yaml" in code
    assert "HARD_STOP_H = 7.0" in code and "'--workers', '4'" in code
    assert "aggregate" not in code                                     # the wrapper prints no summary file


def test_console_shows_no_metric(tmp_path):
    run = _script("arm_kaggle_run")
    ok = ["[data] 100 word pairs", "[extra-test] paksign: 273 clips from paksign_test.csv",
          "[extra-train] arm_sym3 (pairs_csv): 300 clips, 100 words", "[progress] [3/36 runs done, elapsed 0:10, ETA 2:00]",
          "[run] dup3 shots=2 seed=0 n_train=491 n_test=100 classes=100 device=cuda load={}",
          "  epoch 20/200 loss 1.2345", "  stage 2: all layers for 180 epochs", "ValueError: something broke"]
    bad = ["[result] dup3 shots=2 seed=0: all top1/top5 0.450/0.600 clean top1/top5 0.5/0.6",
           "[result-extra] dup3 shots=2 seed=0 paksign: top1/top5 0.200/0.380",
           "| condition | shots | seeds | top1_all (n=100) |", "| dup3 | 2 | 6 | 45.0 +- 1.0 |",
           "[grid] wrote aggregate with top1", "some unknown line 0.4500", "  mean RR 0.45"]
    assert all(run.console_ok(x) for x in ok), [x for x in ok if not run.console_ok(x)]
    assert not any(run.console_ok(x) for x in bad), [x for x in bad if run.console_ok(x)]
    shown = []
    code = run.run_filtered([sys.executable, "-c", "print('[data] 5 word pairs'); print('[result] x top1 0.5'); "
                             "print('| a | b |')"], tmp_path / "sealed.log", out=lambda s, **k: shown.append(s))
    assert code == 0 and shown[0] == "[data] 5 word pairs" and len(shown) == 3
    assert shown[1] == "[runs] 0 of 0 finished" and "2 trainer lines hidden" in shown[2]
    g = tmp_path / "grid"
    g.mkdir()
    for n in ("dup3__shots-2__seed-0.json", "dup3__shots-2__seed-0__paksign__pred.csv", "aggregate.md"):
        (g / n).write_text("x", encoding="utf-8")
    assert run.finished_runs(g) == 1 and run.finished_runs(None) == 0
    assert "[result] x top1 0.5" in (tmp_path / "sealed.log").read_text(encoding="utf-8")


def test_run_step_places_by_relative_path_and_refuses_bad_files(tmp_path, monkeypatch):
    run = _script("arm_kaggle_run")
    src = tmp_path / "data"
    src.mkdir()
    rows = []
    for rel in ("aug_arm/sym/psl_dictionary/3-airport/162-airplane.npz", "aug_arm/pak/psl_dictionary/3-airport/162-airplane.npz",
                "aug_arm/elb/hfad/pk-hfad-1_1.npz"):
        (src / rel.replace("/", "__")).write_bytes(rel.encode())
        rows.append({"flat": rel.replace("/", "__"), "rel_path": rel, "role": "data",
                     "sha256": rc.file_sha256(src / rel.replace("/", "__"))})
    lmk = tmp_path / "lmk"
    assert run.place(src, rows, lmk) == 3
    assert (lmk / rows[0]["rel_path"]).read_bytes() != (lmk / rows[1]["rel_path"]).read_bytes()
    with pytest.raises(run.ks.SetupError, match="overwrite"):
        run.place(src, rows, lmk)
    with pytest.raises(run.ks.SetupError, match="not in the manifest"):
        run.place(src, rows, tmp_path / "lmk2", only={"hfad_rep/person205_front/x.npz"})
    monkeypatch.setattr(ac, "data_files_used", lambda: [r["rel_path"] for r in rows])
    monkeypatch.setattr(ac, "dictionary_takes", lambda: [])
    monkeypatch.setattr(ac, "test_paths", lambda: {"x": [rows[2]["rel_path"]]})
    monkeypatch.setattr(ac, "EXPECTED_N", {"x": 1})
    monkeypatch.setattr(ac, "ARMS", {"a": (2, "n", "p")})
    monkeypatch.setattr(ac, "list_paths", lambda a: [rows[0]["rel_path"]])
    assert run.verify_all(rows, lmk) == {"x": 1}
    (lmk / rows[1]["rel_path"]).write_bytes(b"changed")
    with pytest.raises(run.ks.SetupError, match="SHA-256"):
        run.verify_all(rows, lmk)
    (lmk / rows[1]["rel_path"]).write_bytes(rows[1]["rel_path"].encode())
    monkeypatch.setattr(ac, "EXPECTED_N", {"x": 2})
    with pytest.raises(run.ks.SetupError, match="the plan says 2"):            # a smaller test set is refused
        run.verify_all(rows, lmk)


@needs_data
@pytest.mark.skipif(not (LM / rc.P205_DIR).is_dir(), reason="needs the person205 landmarks")
def test_arm_data_staging(tmp_path):
    kk = _script("arm_kaggle_kernels")
    data = kk.build_arm_data("alifsayali", tmp_path / "rumooz-arm-data")
    man = list(csv.DictReader(open(data / kk.MANIFEST, encoding="utf-8")))
    files = sorted(p.name for p in data.iterdir() if p.suffix == ".npz")
    dat = [r for r in man if r["role"] == "data"]
    assert sorted(r["flat"] for r in dat) == files and len(files) == 641
    assert {r["rel_path"] for r in dat} == set(ac.data_files_used())
    assert all(rc.file_sha256(data / r["flat"]) == rc.file_sha256(LM / r["rel_path"]) == r["sha256"] for r in dat)
    ver = {r["rel_path"] for r in man if r["role"] == "verify"}
    need = {p for ps in ac.test_paths().values() for p in ps if not p.startswith("aug_arm/")}
    need |= {rc.rel_npz(r["npz_path"]) for r in ac.dictionary_takes()} | set(ac.list_paths("dup"))
    assert need <= ver
    src = [r["source"] for r in man if r["role"] == "verify"]
    assert src.count("rumooz-paksign-data") == 41 + 273 and src.count("rumooz-rep-data") == 100
