"""HFAD replication plan (docs/ml/HFAD_REP_PLAN.md): the lists (counts, matching inside each contrast, path
prefixes, no test clip in a training list by (test set, full path), Tasks files frame-aligned with their legacy twins),
the grid (= the Spreadthesign grid apart from the allowed keys; no PakSign in training), the scorer
scripts/rep_stats.py on FAKE grids (no model is run on any test set here), the freeze list and the Kaggle builders
(folders only, nothing uploaded)."""
import csv
import importlib.util
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import rep_common as rc  # noqa: E402

EXP = ROOT / "configs" / "experiments"
LM = ROOT / "data" / "landmarks"
TASKS_LISTS = ["configs/rep_pair_t.csv", "configs/rep_dup_t.csv", "configs/rep_rep_t.csv", "configs/rep_test_hfad_t.csv",
               "configs/rep_test_hassan_t.csv"]
HAVE_TASKS = all((ROOT / p).is_file() for p in TASKS_LISTS)
needs_tasks = pytest.mark.skipif(not HAVE_TASKS, reason="Tasks lists not built yet (rep_make_sets.py after the "
                                                        "Tasks re-extraction)")
KEY = ("npz_path", "start_frame", "end_frame")


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _k(r: dict) -> tuple:
    return tuple(str(r[k]) for k in KEY)


def _by_word(rs):
    out = {}
    for r in rs:
        out.setdefault(r["word_id"], []).append(r)
    return out


SEL = {r["word_id"]: r for r in rc.read_rows(rc.SELECT)}


# --------------------------------------------------------------------- lists

def test_freeze_names_every_tasks_script():
    assert "scripts/tasks_reextract.py" in rc.tasks_scripts()
    assert all(p.startswith("scripts/") and "tasks" in Path(p).name for p in rc.tasks_scripts())


def test_select_csv():
    assert len(SEL) == 100 and set(SEL) == {r["word_id"] for r in rc.read_rows("configs/test_pairs_100.csv")}
    for r in SEL.values():
        assert r["npz_path"] == f"{rc.P205_DIR}/pk-hfad-1_{r['hfad_gloss']}.npz" and (LM / r["npz_path"]).is_file()
        assert 0 <= int(r["start_frame"]) <= int(r["end_frame"]) < int(r["n_frames"])
        assert r["method"] in ("rest", "whole_fallback") and r["same_sign"] in rc.SAME_SIGN_VALUES
        assert r["hands"] in ("one", "two")
        lo, hi = sorted((float(r["dict_path_left"]), float(r["dict_path_right"])))
        assert (r["hands"] == "two") == (lo >= rc.TWO_HANDED_RATIO * hi)
        if r["method"] != "whole_fallback":
            assert (int(r["end_frame"]) - int(r["start_frame"]) + 1) >= rc.MIN_KEEP * int(r["n_frames"])
        assert (int(r["width"]), int(r["height"])) == (1080, 1920)


def test_same_sign_is_the_stage0_flag_and_defines_the_p205_clean_subset():
    st0 = {r["word_id"]: r[rc.SAME_SIGN_COL] for r in rc.read_rows(rc.SAME_SIGN_CSV)}
    assert all(SEL[w]["same_sign"] == st0[w] for w in SEL)
    assert Counter(r["same_sign"] for r in SEL.values()) == {"same": 46, "variant": 49, "different": 5}
    rs = _script("rep_stats")
    for t in rc.P205_TESTS:
        assert rs.subsets(t)["clean"] == {w for w in SEL if st0[w] == "same"} and len(rs.subsets(t)["clean"]) == 46
    assert rs.subsets("hfad")["clean"] == {str(w) for w in json.loads((ROOT / "configs/test_subsets.json").read_text())["clean"]}


def test_person205_lists_match_the_select_csv():
    train = rc.read_rows("configs/rep_train.csv")
    p205, cut = rc.read_rows("configs/rep_test_p205.csv"), rc.read_rows("configs/rep_test_p205_cut.csv")
    assert len(train) == len(p205) == len(cut) == 100
    assert [r["word_id"] for r in train] == sorted(SEL, key=int)
    for r in train:
        assert _k(r) == _k(SEL[r["word_id"]]) and r["signer"] == "person205"
    for r in cut:
        assert _k(r) == _k(SEL[r["word_id"]])
    for r in p205:
        assert r["npz_path"] == SEL[r["word_id"]]["npz_path"] and r["start_frame"] == r["end_frame"] == ""


@needs_tasks
def test_tasks_lists_are_the_legacy_lists_by_path_mapping():
    pair, dup = _by_word(rc.read_rows("configs/st_pair.csv")), {r["word_id"]: r for r in rc.read_rows("configs/st_dup_takes.csv")}
    rep = {r["word_id"]: r for r in rc.read_rows("configs/rep_train.csv")}
    pt, dt, rt = (_by_word(rc.read_rows(f"configs/rep_{n}.csv")) for n in ("pair_t", "dup_t", "rep_t"))
    assert [len(rc.read_rows(f"configs/rep_{n}.csv")) for n in ("pair_t", "dup_t", "rep_t")] == [200, 300, 300]
    tmap = lambda r: (rc.to_tasks(r["npz_path"]), r["start_frame"], r["end_frame"])  # noqa: E731
    for w in pair:
        assert [_k(r) for r in pt[w]] == [tmap(r) for r in pair[w]]                # same takes, same frames
        assert [_k(r) for r in dt[w]] == [tmap(r) for r in pair[w]] + [tmap(dup[w])]   # + take 1 again
        assert [_k(r) for r in rt[w]] == [tmap(r) for r in pair[w]] + [_k(rep[w])]     # + the person205 clip
    hf = rc.read_rows("configs/rep_test_hfad_t.csv")
    assert [(r["word_id"], r["npz_path"]) for r in hf] == [(r["word_id"], rc.to_tasks(r["npz_path"])) for r in rc.test_rows("hfad")]
    assert all(r["start_frame"] == r["end_frame"] == "" for r in hf)
    ht, h = rc.read_rows("configs/rep_test_hassan_t.csv"), rc.read_rows("configs/hassan_test_pairs.csv")
    assert [tuple(map(str, _k(r))) for r in ht] == [tmap(r) for r in h]


@needs_tasks
def test_counts_match_inside_each_contrast():
    for arm, n in rc.CLIPS_PER_WORD.items():
        bw = _by_word(rc.read_rows(rc.ARMS[arm][2]))
        assert len(bw) == 100 and all(len(v) == n for v in bw.values()), arm
    for t, n in rc.EXPECTED_N.items():
        ps = rc.test_paths()[t]
        assert len(ps) == len(set(ps)) == n, t
    dedup = sorted(SEL[w]["english_label"] for w, v in _by_word(rc.read_rows("configs/rep_pair_t.csv")).items()
                   if _k(v[0]) == _k(v[1]))
    assert dedup == sorted(["Four", "Good", "House", "See", "Six", "Start", "Tomorrow", "Week", "do"])


@needs_tasks
def test_path_prefixes_by_list():
    """hfad_rep/ only in the rep lists and the p205 test lists; tasks/ only in the _t lists and _t test sets."""
    lists = {a: rc.list_paths(a) for a in rc.ARMS if rc.ARMS[a][2]}
    for a, ps in lists.items():
        assert any(p.startswith(rc.P205_DIR + "/") for p in ps) == (a in ("rep", "rep_t")), a
        assert all(p.startswith(rc.P205_DIR + "/") for p in ps) == (a == "rep"), a
        assert any(p.startswith("tasks/") for p in ps) == a.endswith("_t"), a
        assert not any(p.startswith("hfad_rep/") and not p.startswith(rc.P205_DIR + "/") for p in ps)
    for t, ps in rc.test_paths().items():
        assert all(p.startswith(rc.P205_DIR + "/") for p in ps) == (t in rc.P205_TESTS), t
        assert all(p.startswith("tasks/") for p in ps) == t.endswith("_t"), t
        assert not any(p.startswith(("tasks/", "hfad_rep/")) for p in ps) or t.endswith("_t") or t in rc.P205_TESTS


@needs_tasks
def test_no_test_clip_in_any_training_list_by_test_set_and_full_path():
    rs = _script("rep_stats")
    tp = rc.test_paths()
    for arm in rc.ARMS:
        exp = set(rs.expected_train(arm))
        for t in rc.TESTS:
            hit = exp & set(tp[t])
            if t in rc.P205_TESTS and arm in rc.TRAINS_ON_P205:
                assert hit and t not in rc.scored_tests(arm)           # person205 trains here, so never scored here
            else:
                assert not hit, (arm, t)
        assert all(p.startswith(rs.ALLOWED_TRAIN) for p in exp), arm
    # equal names, different files: names alone would raise a false alarm (review M6)
    names = lambda t: {Path(p).name for p in tp[t]}  # noqa: E731
    assert names("p205") == names("hfad") == names("hfad_t") and not set(tp["p205"]) & set(tp["hfad"])
    rs.check_lists()


@needs_tasks
def test_tasks_files_are_frame_aligned_twins():
    used = [p for p in rc.data_files_used() if p.startswith("tasks/")]
    assert len(used) == len(set(used)) and used
    assert rc.twin_problems(used) == []


def test_twin_check_catches_a_bad_twin(tmp_path):
    from rumooz_ml.landmarks_io import save_clip_v2

    lm = np.full((5, 543, 3), np.nan, np.float32)
    save_clip_v2(tmp_path / "hfad/x.npz", lm, {"width": 640, "height": 480, "fps": 25.0})
    save_clip_v2(tmp_path / "tasks/hfad/x.npz", lm, {"width": 640, "height": 480, "fps": 25.0})
    assert rc.twin_problems(["tasks/hfad/x.npz"], tmp_path) == []                     # t_ms absent in both
    save_clip_v2(tmp_path / "tasks/hfad/x.npz", lm, {"width": 640, "height": 480, "fps": 25.0},
                 t_ms=np.arange(5) * 40.0)
    assert "absent" in rc.twin_problems(["tasks/hfad/x.npz"], tmp_path)[0]           # present in one only
    save_clip_v2(tmp_path / "hassan/x.npz", lm, {"width": 1920, "height": 1080, "fps": 30.0}, t_ms=np.arange(5) * 1000 / 30)
    save_clip_v2(tmp_path / "tasks/hassan/x.npz", lm, {"width": 1920, "height": 1080, "fps": 30.0},
                 t_ms=np.round(np.arange(5) * 1000 / 30))
    assert "t_ms differs" in rc.twin_problems(["tasks/hassan/x.npz"], tmp_path)[0]   # whole-ms rounding is not equal
    save_clip_v2(tmp_path / "tasks/hassan/x.npz", lm, {"width": 1920, "height": 1080, "fps": 30.0},
                 t_ms=np.arange(5) * 1000 / 30)
    assert rc.twin_problems(["tasks/hassan/x.npz"], tmp_path) == []
    save_clip_v2(tmp_path / "tasks/hfad/x.npz", lm[:4], {"width": 640, "height": 480, "fps": 25.0})
    assert "frames" in rc.twin_problems(["tasks/hfad/x.npz"], tmp_path)[0]
    save_clip_v2(tmp_path / "tasks/hfad/x.npz", lm, {"fps": 25.0})                    # no geometry: must not pass
    assert "width" in rc.twin_problems(["tasks/hfad/x.npz"], tmp_path)[0]
    assert "missing" in rc.twin_problems(["tasks/hfad/y.npz"], tmp_path)[0]


# --------------------------------------------------------------------- grid

GRID = yaml.safe_load(rc.GRID_YAML.read_text(encoding="utf-8"))
ST = yaml.safe_load(rc.ST_GRID_YAML.read_text(encoding="utf-8"))


def test_grid_is_the_spreadthesign_grid_apart_from_the_allowed_keys():
    g, s = json.loads(json.dumps(GRID)), json.loads(json.dumps(ST))
    assert g["name"] == "rep_grid" and g["paths"].pop("out_dir") == "results/rep_grid"
    s["paths"].pop("out_dir")
    for k in set(g) | set(s):
        if k not in ("name", "conditions", "eval"):
            assert g[k] == s[k], k
    assert {k: v for k, v in g["eval"].items() if k != "extra_test_sets"} == \
        {k: v for k, v in s["eval"].items() if k != "extra_test_sets"}
    assert g["eval"]["test_on"] == "hfad" and g["shots"] == [0, 2] and g["seeds"] == list(rc.SEEDS)
    assert list(g["conditions"]) == list(rc.ARMS)
    for a in rc.REPRO_ARMS:                                            # the Spreadthesign conditions, unchanged
        assert g["conditions"][a] == s["conditions"][a], a
    base = {k: v for k, v in s["conditions"]["ctrl"].items() if k != "shots"}
    for a, (shots, name, path) in rc.ARMS.items():
        c = dict(g["conditions"][a])
        assert c.pop("shots") == [shots], a
        x = c.pop("extra_train", None)
        assert c == base, a
        if name is None:
            assert x is None
        else:
            assert x == {"name": name, "kind": "pairs_csv", "pairs_csv": path, "source": rc.ARM_SOURCE[a][0],
                         "signer_id": rc.ARM_SOURCE[a][1]}, a
    names = [c["extra_train"]["name"] for c in g["conditions"].values() if "extra_train" in c]
    assert len(names) == len(set(names)) == 6 and {"st_dup", "st_pair"} <= set(names)


def test_grid_test_sets_are_the_plans():
    xs = GRID["eval"]["extra_test_sets"]
    assert xs[:2] == ST["eval"]["extra_test_sets"]                     # paksign, hassan exactly as before
    assert sorted(x["name"] for x in xs) == sorted(rc.TESTS[1:]) and len(xs) == 6
    for x in xs:
        csv_, sub, source, signer, _, _ = rc.TEST_SETS[x["name"]]
        assert (x["pairs_csv"], x.get("subsets_json"), x["source"], x["signer_id"]) == (csv_, sub, source, signer)
    assert {x["name"]: x["source"] for x in xs}["hfad_t"] == "hfad"   # Tasks twins: the legacy geometry fallback
    assert {x["name"]: x["source"] for x in xs}["hassan_t"] == "hassan"
    assert rc.TEST_SETS["hfad"][0] == GRID["paths"]["pairs_csv"]


def test_grid_passes_the_paksign_guards():
    assert rc.GRID_YAML not in set(EXP.glob("*.yaml"))                # out of the frozen PakSign guard's glob
    rest = {k: v for k, v in GRID.items() if k != "eval"}
    assert "paksign" not in json.dumps(rest).lower()
    for a in rc.ARMS:
        if rc.ARMS[a][2] and (ROOT / rc.ARMS[a][2]).is_file():
            assert not any("paksign" in p for p in rc.list_paths(a)), a
    sys.path.insert(0, str(ROOT / "tests"))
    pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from test_fdmse import test_no_config_anywhere_trains_on_paksign

    test_no_config_anywhere_trains_on_paksign()


# --------------------------------------------------------------------- scorer on fake grids

def _fake_landmarks(root: Path) -> Path:
    for a in rc.ARMS:
        for p in rc.list_paths(a):
            f = root / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"x" * (len(f.name) + 7))
    return root


PRESENCE = {t: {"clips": rc.EXPECTED_N[t], "frames": {"all": 1, "rest": 1, "raised": 0},
                **{f"{s}_{k}": 0.5 for s in ("left", "right") for k in ("all", "rest", "raised")}} for t in rc.TESTS}


def _fake_grid(d: Path, rs, lm: Path, good=None, test_good=None, noise=0.3, commit="abc1234"):
    """42 fake runs: logits = shared noise (per seed and test set) + arm noise + good[arm] (+ test_good[(arm, test)])
    on the true class."""
    good, test_good = good or {}, test_good or {}
    d.mkdir(parents=True, exist_ok=True)
    classes = [r["word_id"] for r in rc.read_rows("configs/test_pairs_100.csv")]
    cid = {c: i for i, c in enumerate(classes)}
    rows = {t: rc.test_rows(t) for t in rc.TESTS}
    hashes = {a: sorted(rs.list_hashes(a, lm, d / "none.json"))[0] for a in rc.ARMS if rc.ARMS[a][1]}
    n_main = len(rs.dictionary_takes())
    ts, dh = _frozen_hashes(rs)                                        # what a correct run records (real test files)
    xt = {t: {"n_clips": rc.EXPECTED_N[t], "hash": sorted(ts[t])[0]} for t in rc.TESTS[1:]}
    for ai, arm in enumerate(rc.ARMS):
        for s in rc.SEEDS:
            st = rc.stem(arm, s)
            exp = rs.expected_train(arm)
            rec = {"condition": arm, "shots": str(rc.shots(arm)), "seed": s, "spec": {"ckpt": "joint_stgcn/joint_stgcn.ckpt"},
                   "class_order": classes, "train_clips": [f"{Path(p).name}#1" for p in exp], "n_train": len(exp),
                   "train_cfg": {"epochs": 200}, "loader_cfg": {"x": 1}, "select_kw": {"d": True}, "data_hash": dh,
                   "git_commit": commit, "extra_test_sets": xt}
            if rc.ARMS[arm][1]:
                rec.update(extra_train_name=rc.ARMS[arm][1], n_train_main=n_main if rc.shots(arm) == 2 else 0,
                           n_extra_train=len(rc.list_paths(arm)), extra_train_hash=hashes[arm])
            for ti, t in enumerate(rc.TESTS):
                base = np.random.default_rng(100 * s + ti).normal(size=(len(rows[t]), 100))
                lg = base + noise * np.random.default_rng(1000 + 100 * s + 10 * ti + ai).normal(size=base.shape)
                for i, r in enumerate(rows[t]):
                    lg[i, cid[r["word_id"]]] += good.get(arm, 1.0) + test_good.get((arm, t), 0.0)
                lg = lg.astype(np.float32)
                np.save(d / f"{st}{rc.SUFFIX[t]}__logits.npy", lg)
                y = np.array([cid[r["word_id"]] for r in rows[t]])
                rank = (lg > lg[np.arange(len(y)), y][:, None]).sum(1) + 1
                pre = "" if t == "hfad" else f"_{t}"                      # what train.run_one records per test set
                rec.update({f"top1{pre}": float((rank == 1).mean()), f"top5{pre}": float((rank <= 5).mean()),
                            f"n_test{pre}": len(y)})
                with open(d / f"{st}{rc.SUFFIX[t]}__pred.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if t == "hfad":                                   # the main test set's file has no frame columns
                        w.writerow(["word_id", "label", "npz", "correct_top1", "top5_pred_word_ids"])
                        for r in rows[t]:
                            w.writerow([r["word_id"], r["english_label"], Path(r["npz_path"]).name, 0, ""])
                    else:
                        w.writerow(["word_id", "label", "npz", "start_frame", "end_frame", "correct_top1",
                                    "top5_pred_word_ids"])
                        for r in rows[t]:
                            w.writerow([r["word_id"], r["english_label"], Path(r["npz_path"]).name,
                                        r.get("start_frame") or "", r.get("end_frame") or "", 0, ""])
            (d / f"{st}.json").write_text(json.dumps(rec), encoding="utf-8")
    return d


_HASHES = {}


def _frozen_hashes(rs):
    if not _HASHES:
        _HASHES["v"] = (rs.test_hash_candidates(), sorted(rs.data_hash_candidates()))
    ts, dh = _HASHES["v"]
    return ts, dh[0]


def _fake_ref(grid: Path, ref: Path) -> Path:
    """The Spreadthesign run's saved ctrl / dup / pair = copies of the fake ones (an exact reproduction)."""
    ref.mkdir(parents=True, exist_ok=True)
    for a in rc.REPRO_ARMS:
        for f in grid.glob(f"{a}__shots-*"):
            if "__hfad_t" in f.name or "__hassan_t" in f.name or "__p205" in f.name:
                continue
            shutil.copy2(f, ref / f.name)
    return ref


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    if not HAVE_TASKS:
        pytest.skip("Tasks lists not built yet")
    rs = _script("rep_stats")
    tmp = tmp_path_factory.mktemp("rep")
    lm = _fake_landmarks(tmp / "lm")
    grid = _fake_grid(tmp / "helped", rs, lm, good={"rep": 2.5, "rep_t": 2.5})
    return SimpleNamespace(rs=rs, tmp=tmp, lm=lm, grid=grid, ref=_fake_ref(grid, tmp / "ref"))


def _run(fake, grid, out, ref=None, **kw):
    return fake.rs.run(grid, out, ref_grid=ref or fake.ref, check_freeze=False, lm_root=fake.lm,
                       kaggle_manifest=fake.tmp / "none.json", presence=PRESENCE, **kw)


def _grid(fake, name, **kw):
    g = _fake_grid(fake.tmp / name, fake.rs, fake.lm, **kw)
    return g, _fake_ref(g, fake.tmp / f"ref_{name}")


def test_scorer_helped_and_the_role_decision(fake):
    res = _run(fake, fake.grid, fake.tmp / "out")
    assert res["reproduction"] == "exact"
    assert res["q3"] == "HELPED" and res["q5"] == "HELPED" and res["role"] == "training"
    assert res["q3_contrast"]["tests"] == ["hassan", "paksign"] and res["q5_contrast"]["tests"] == ["hassan_t", "paksign"]
    assert res["dropped"] == {"rep": ["p205", "p205_cut"], "rep_t": ["p205", "p205_cut"]}
    c = res["q3_contrast"]
    assert c["floor"] == rc.FLOOR["q3"] and res["q5_contrast"]["floor"] == rc.FLOOR["q5"]
    assert c["se"] ** 2 >= c["se_boot"] ** 2 + rc.FLOOR["q3"] / 6 - 1e-12
    for x in c["t"].values():                                           # per test set: var / 6, no floor
        assert abs(x["se"] ** 2 - (x["se_boot"] ** 2 + x["seed_var"] / 6)) < 1e-9
    for k in ("q1_contrast",):                                         # Q1 and Q4 group means: no floor
        assert res["stage1"][k]["floor"] is None
    assert res["q4_tasks_group"]["floor"] is None and res["q4_old_group"]["floor"] is None
    assert res["stage1"]["q1"] == "no clear extractor effect"           # ctrl reads both versions equally here
    text = (fake.tmp / "out" / "REP.md").read_text(encoding="utf-8")
    assert res["stage1"]["levels"]["p205"]["top1_clean"] is not None and res["stage1"]["levels"]["p205_cut"]["top1_clean"] is not None
    assert "p205 top1 clean" in json.dumps(res["levels"]["ctrl"]) and "p205_cut top1 clean" in json.dumps(res["levels"]["pair"])
    assert any(k.startswith("same_sign=different") for k in res["splits"]) and any(k.startswith("hands=two") for k in res["splits"])
    for s in ("reproduction exact", "**Q1: no clear extractor effect**", "**Q3: HELPED**", "same dictionary as the "
              "added signer", "Hand presence", "Per word on p205", "`hands`", "`same_sign`", "person205 joins",
              "rest frames (p205_cut - p205)", "cells dropped"):
        assert s in text, s
    assert (fake.tmp / "out" / "levels.csv").is_file() and (fake.tmp / "out" / "rep_results.json").is_file()


def test_scorer_unclear_hurt_and_hfad_never_counts(fake):
    g, r = _grid(fake, "null")
    res = _run(fake, g, fake.tmp / "o_null", ref=r)
    assert res["q3"] == res["q5"] == "UNCLEAR" and res["role"] == "test"
    g, r = _grid(fake, "hurt", good={"rep": 0.0, "rep_t": 0.0})
    res = _run(fake, g, fake.tmp / "o_hurt", ref=r)
    assert res["q3"] == "HURT" and res["role"] == "test" and any(h["harm"] for h in res["harm_top1"].values())
    # a large gain on HFAD alone changes nothing: HFAD never counts (plan §6)
    g, r = _grid(fake, "hfadonly", test_good={("rep", "hfad"): 4.0, ("rep_t", "hfad_t"): 4.0})
    res = _run(fake, g, fake.tmp / "o_hfad", ref=r)
    assert res["q3"] == res["q5"] == "UNCLEAR" and res["q3_hfad"]["d"] > 0.2 and res["q5_hfad_t"]["d"] > 0.2


def test_scorer_blocked_verdict_and_the_both_rule(fake):
    # rep helps Hassan a lot and hurts PakSign: the summary may pass, the verdict must not be HELPED
    g, r = _grid(fake, "blocked", test_good={("rep", "hassan"): 4.0, ("rep", "paksign"): -1.0})
    res = _run(fake, g, fake.tmp / "o_blk", ref=r)
    assert res["q3_contrast"]["t"]["paksign"]["d"] < 0 and res["q3"] == "UNCLEAR" and res["role"] == "test"
    rs = fake.rs
    t = lambda *ds: {k: {"d": d, "se": 0.01} for k, d in zip(("hassan", "paksign"), ds)}  # noqa: E731
    assert rs.decide({"d": 0.05, "se": 0.01, "t": t(0.05, 0.05)}) == "HELPED"
    assert rs.decide({"d": 0.05, "se": 0.01, "t": t(0.1, -0.001)}) == "UNCLEAR"    # not > 0 in BOTH
    assert rs.decide({"d": 0.05, "se": 0.01, "t": t(0.15, -0.05)}) == "UNCLEAR"    # one clearly negative
    assert rs.decide({"d": -0.05, "se": 0.01, "t": t(-0.05, -0.05)}) == "HURT"
    assert rs.decide({"d": -0.05, "se": 0.01, "t": t(-0.1, 0.0)}) == "UNCLEAR"     # not < 0 in both
    assert rs.decide({"d": 0.01, "se": 0.01, "t": t(0.05, 0.05)}) == "UNCLEAR"     # d below 1.645 SE


def test_stage1_q1_reads_an_extractor_loss(fake):
    g, r = _grid(fake, "q1", test_good={("ctrl", "hfad_t"): -0.8, ("ctrl", "hassan_t"): -0.8})
    res = _run(fake, g, fake.tmp / "o_q1", ref=r)
    assert res["stage1"]["q1"] == "the Tasks extractor costs accuracy" and res["stage1"]["q1_contrast"]["d"] < 0


def test_seed_floor_is_a_maximum(fake, monkeypatch):
    monkeypatch.setitem(rc.FLOOR, "q3", 1.0)
    c = _run(fake, fake.grid, fake.tmp / "o_floor")["q3_contrast"]
    assert c["seed_var"] < 1.0 and abs(c["se"] ** 2 - (c["se_boot"] ** 2 + 1.0 / 6)) < 1e-9


def _copy(fake, name):
    d = fake.tmp / name
    shutil.copytree(fake.grid, d)
    return d


def _edit(path: Path, **kw):
    rec = json.loads(path.read_text())
    rec.update(kw)
    path.write_text(json.dumps(rec))
    return rec


def test_scorer_refuses_leaks_wrong_hashes_counts_and_short_sets(fake):
    d = _copy(fake, "badhash")
    _edit(d / "rep__shots-2__seed-3.json", extra_train_hash="0" * 12)
    with pytest.raises(SystemExit, match="extra_train_hash"):
        _run(fake, d, fake.tmp / "o1")
    d = _copy(fake, "leak")
    rec = json.loads((d / "pair_t__shots-0__seed-1.json").read_text())
    rec["train_clips"][-1] = f"{Path(rc.test_paths()['paksign'][0]).name}#1"
    (d / "pair_t__shots-0__seed-1.json").write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="other than its frozen lists"):
        _run(fake, d, fake.tmp / "o2")
    d = _copy(fake, "count")
    _edit(d / "pair__shots-0__seed-0.json", n_train_main=191)
    with pytest.raises(SystemExit, match="counts"):
        _run(fake, d, fake.tmp / "o3")
    d = _copy(fake, "short")                                           # a test set one clip short
    f = d / "ctrl__shots-2__seed-2__hassan_t__pred.csv"
    lines = f.read_text(encoding="utf-8").splitlines()
    f.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    np.save(d / "ctrl__shots-2__seed-2__hassan_t__logits.npy", np.load(d / "ctrl__shots-2__seed-2__hassan_t__logits.npy")[:-1])
    with pytest.raises(SystemExit, match="not the frozen"):
        _run(fake, d, fake.tmp / "o4")
    d = _copy(fake, "loaded")                                          # the run itself loaded fewer clips
    rec = json.loads((d / "dup_t__shots-0__seed-4.json").read_text())
    rec["extra_test_sets"]["p205_cut"]["n_clips"] = 99
    for f in d.glob("*.json"):                                        # (all runs alike, so only the count trips)
        r2 = json.loads(f.read_text())
        r2["extra_test_sets"] = rec["extra_test_sets"]
        f.write_text(json.dumps(r2))
    with pytest.raises(SystemExit, match="loaded 99 p205_cut clips"):
        _run(fake, d, fake.tmp / "o5")


def _swap(d: Path, a: str, b: str):
    tmp = d / "swap.tmp"
    (d / a).rename(tmp)
    (d / b).rename(d / a)
    tmp.rename(d / b)


def test_scorer_tells_twin_test_sets_apart(fake):
    """Twin sets share file names: swapping a run's files between them, or a wrong word on a clip, must be refused
    (scorer review, item 1)."""
    d = _copy(fake, "swap_cut")                                        # start / end columns disagree with the list
    for k in ("__pred.csv", "__logits.npy"):
        _swap(d, f"ctrl__shots-2__seed-0__p205{k}", f"ctrl__shots-2__seed-0__p205_cut{k}")
    with pytest.raises(SystemExit, match="is frames"):
        _run(fake, d, fake.tmp / "o_sw1")
    d = _copy(fake, "swap_t")                                          # identical rows: the run's own record decides
    for s in rc.SEEDS:
        for k in ("__pred.csv", "__logits.npy"):
            _swap(d, f"dup__shots-2__seed-{s}__hassan{k}", f"dup__shots-2__seed-{s}__hassan_t{k}")
    with pytest.raises(SystemExit, match="does not give what the run recorded"):
        _run(fake, d, fake.tmp / "o_sw2")
    d = _copy(fake, "word")
    f = d / "rep__shots-2__seed-0__hassan__pred.csv"
    rows = list(csv.reader(open(f, encoding="utf-8")))
    rows[3][0] = rows[4][0]
    with open(f, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    with pytest.raises(SystemExit, match="has word"):
        _run(fake, d, fake.tmp / "o_sw3")
    d = _copy(fake, "tshash")                                          # a run recorded another test-set file set
    rec = json.loads((d / "pair_t__shots-0__seed-3.json").read_text())
    for f in d.glob("*.json"):
        r2 = json.loads(f.read_text())
        r2["extra_test_sets"]["hassan_t"]["hash"] = "0" * 12
        f.write_text(json.dumps(r2))
    with pytest.raises(SystemExit, match="test-set hash"):
        _run(fake, d, fake.tmp / "o_sw4")
    d = _copy(fake, "dhash")
    for f in d.glob("*.json"):
        _edit(f, data_hash="0" * 12)
    with pytest.raises(SystemExit, match="data_hash"):
        _run(fake, d, fake.tmp / "o_sw5")
    assert rec["extra_test_sets"]["hassan_t"]["hash"] in fake.rs.test_hash_candidates()["hassan_t"]


def test_scorer_refuses_copied_runs_and_missing_files_and_lists_extra_ones(fake):
    d = _copy(fake, "copied")                                          # rep seed 1's hassan = seed 0's, record too
    for k in ("__pred.csv", "__logits.npy"):
        shutil.copy2(d / f"rep__shots-2__seed-0__hassan{k}", d / f"rep__shots-2__seed-1__hassan{k}")
    r0 = json.loads((d / "rep__shots-2__seed-0.json").read_text())
    _edit(d / "rep__shots-2__seed-1.json", top1_hassan=r0["top1_hassan"], top5_hassan=r0["top5_hassan"])
    with pytest.raises(SystemExit, match="byte-identical hassan logits"):
        _run(fake, d, fake.tmp / "o_cp")
    d = _copy(fake, "onefile")
    (d / "pair_t__shots-0__seed-2__hfad_t__logits.npy").unlink()
    with pytest.raises(SystemExit, match="expected files missing"):  # a clean refusal, not a traceback
        _run(fake, d, fake.tmp / "o_mf")
    d = _copy(fake, "seed6")
    for f in list(d.glob("rep__shots-2__seed-0*")):
        shutil.copy2(f, d / f.name.replace("seed-0", "seed-6"))
    res = _run(fake, d, fake.tmp / "o_s6")
    assert res["unexpected_files"] and all("seed-6" in n for n in res["unexpected_files"])
    assert "rep__shots-2__seed-6.json" in (fake.tmp / "o_s6" / "REP.md").read_text(encoding="utf-8")
    assert _run(fake, fake.grid, fake.tmp / "o_s0")["unexpected_files"] == []


def test_eleven_way_top1_counts_a_tie_for_the_model(tmp_path):
    rs = _script("rep_stats")
    classes = [r["word_id"] for r in rc.read_rows("configs/test_pairs_100.csv")]
    w11 = rs.PAK_WORDS
    lg = np.zeros((1, 100), np.float32)
    lg[0, classes.index(w11[0])] = lg[0, classes.index(w11[1])] = 5.0   # true word tied with another of the 11
    np.save(tmp_path / "l.npy", lg)
    (tmp_path / "p.csv").write_text(f"word_id,label,npz\n{w11[1]},x,a.npz\n", encoding="utf-8")
    m = rs.clip_metrics(tmp_path / "p.csv", tmp_path / "l.npy", classes)["a.npz"]
    assert m["t11"] == m["top1"] == 1.0 and m["rr"] == 1.0 and m["tie"] == 1.0 and m["top1_strict"] == 0.0


@pytest.mark.skipif(not (rc.ST_REF_GRID / "ctrl__shots-2__seed-0.json").is_file() or not (LM / "hassan").is_dir(),
                    reason="needs the Spreadthesign run's outputs and the landmarks")
def test_frozen_hash_rules_reproduce_the_real_spreadthesign_run():
    """A correct grid is not refused: the candidate rules give the real run's recorded hashes (hassan, paksign and,
    for hfad, the data hash), and its recorded top-1 / top-5 equal what its logits files give."""
    rs = _script("rep_stats")
    ts = rs.test_hash_candidates()
    rec = json.loads((rc.ST_REF_GRID / "ctrl__shots-2__seed-0.json").read_text())
    assert rec["extra_test_sets"]["hassan"]["hash"] == "f2c52d3189db" and "f2c52d3189db" in ts["hassan"]
    assert rec["extra_test_sets"]["paksign"]["hash"] == "538c7208953a" and "538c7208953a" in ts["paksign"]
    assert rec["data_hash"] == "8f9ea3ffc3cc" and "8f9ea3ffc3cc" in rs.data_hash_candidates()
    for arm, sh in (("ctrl", 2), ("dup", 2), ("pair", 0)):
        for s in (0, 3):
            st = f"{arm}__shots-{sh}__seed-{s}"
            rec = json.loads((rc.ST_REF_GRID / f"{st}.json").read_text())
            for t in rc.LEGACY_TESTS:
                m = rs.clip_metrics(rc.ST_REF_GRID / f"{st}{rc.SUFFIX[t]}__pred.csv",
                                    rc.ST_REF_GRID / f"{st}{rc.SUFFIX[t]}__logits.npy", rec["class_order"])
                assert rs.json_metric_problems(rec, t, m) == [], (st, t)


def test_scorer_refuses_non_finite_logits_and_mixed_settings(fake):
    d = _copy(fake, "nan")
    f = d / "rep_t__shots-0__seed-4__hassan_t__logits.npy"
    lg = np.load(f)
    lg[3] = np.nan
    np.save(f, lg)
    with pytest.raises(SystemExit, match="non-finite"):
        _run(fake, d, fake.tmp / "o_nan")
    d = _copy(fake, "settings")
    _edit(d / "dup__shots-2__seed-5.json", train_cfg={"epochs": 1})
    with pytest.raises(SystemExit, match="differs from .* in \\['train_cfg'\\]"):
        _run(fake, d, fake.tmp / "o_set")
    assert _run(fake, fake.grid, fake.tmp / "o_ties")["ties"]["ties"] == 0


def test_reproduction_exact_approximate_and_stop(fake):
    ref = fake.tmp / "ref_approx"
    shutil.copytree(fake.ref, ref)
    f = ref / "dup__shots-2__seed-2__hassan__logits.npy"
    lg = np.load(f)
    lg[0, 0] += 1e-3
    np.save(f, lg)
    res = _run(fake, fake.grid, fake.tmp / "o_ap", ref=ref)              # settings / hashes as frozen: go on, say so
    assert res["reproduction"] == "approximate" and 0 < res["reproduction_stats"]["max_abs_diff"] < 0.01
    assert "reproduction approximate" in (fake.tmp / "o_ap" / "REP.md").read_text(encoding="utf-8")
    rs = fake.rs
    st, _, _ = rs.reproduction(fake.grid, ref, frozen={})                 # code commit check: clean commit, no files
    assert st == "approximate"
    dirty = _copy(fake, "dirty")
    for p in dirty.glob("*.json"):
        _edit(p, git_commit="abc1234-dirty")
    assert rs.reproduction(dirty, ref, frozen={})[0] == "fail"             # not exact and not a clean commit
    assert rs.reproduction(dirty, fake.ref, frozen={})[0] == "exact"
    ref2 = fake.tmp / "ref_set"
    shutil.copytree(fake.ref, ref2)
    _edit(ref2 / "pair__shots-0__seed-1.json", train_cfg={"epochs": 100})
    with pytest.raises(SystemExit, match="reproduction gate failed"):    # a setting differs: stop
        _run(fake, fake.grid, fake.tmp / "o_h", ref=ref2)
    assert "STOPPED" in (fake.tmp / "o_h" / "REP.md").read_text(encoding="utf-8")
    ref4 = fake.tmp / "ref_dh"                                          # data hash differs from the reference run:
    shutil.copytree(fake.ref, ref4)                                    # fine while logits are identical, a stop if not
    _edit(ref4 / "ctrl__shots-2__seed-0.json", data_hash="other")
    assert rs.reproduction(fake.grid, ref4, frozen=None)[0] == "exact"
    shutil.copy2(ref / "dup__shots-2__seed-2__hassan__logits.npy", ref4 / "dup__shots-2__seed-2__hassan__logits.npy")
    assert rs.reproduction(fake.grid, ref4, frozen=None)[0] == "fail"
    ref3 = fake.tmp / "ref_missing"
    shutil.copytree(fake.ref, ref3)
    (ref3 / "ctrl__shots-2__seed-1__paksign__logits.npy").unlink()
    with pytest.raises(SystemExit, match="reproduction gate failed"):
        _run(fake, fake.grid, fake.tmp / "o_m", ref=ref3)
    assert "not found" in (fake.tmp / "o_m" / "REP.md").read_text(encoding="utf-8")


def test_scorer_refuses_without_addendum_1(tmp_path, monkeypatch):
    plan = tmp_path / "plan.md"
    plan.write_text("# plan\n## 1. Background\n", encoding="utf-8")
    monkeypatch.setattr(rc, "PLAN", plan)
    with pytest.raises(SystemExit, match="no Addendum 1"):
        _script("rep_stats").run(tmp_path, tmp_path / "out")
    if HAVE_TASKS:
        core = rc.core_files()
        assert set(core) <= set(rc.freeze_files()) and not any(x in p for p in core for x in ("identity/", "qc/", ".task"))
        good = "\n".join(f"- `{p}` sha256 `{rc.text_sha256(rc.ROOT / p)}`" for p in core)
        plan.write_text(f"# plan\n## Addendum 1: freeze\n{good}\n- plan text frozen at commit `abc1234`\n",
                        encoding="utf-8")
        with pytest.raises(SystemExit, match="differs from commit"):  # the core suffices: globbed extras not required
            rc.check_frozen()
        less = "\n".join(good.splitlines()[1:])
        plan.write_text(f"# plan\n## Addendum 1: freeze\n{less}\n- plan text frozen at commit `abc1234`\n",
                        encoding="utf-8")
        with pytest.raises(SystemExit, match="does not freeze 1 core"):
            rc.check_frozen()
        extra = good + "\n- `results/analysis_hfad_rep/identity/p205_same_sign.csv` sha256 `" + "0" * 64 + "`"
        plan.write_text(f"# plan\n## Addendum 1: freeze\n{extra}\n- plan text frozen at commit `abc1234`\n",
                        encoding="utf-8")
        with pytest.raises(SystemExit, match="changed or missing"):  # a listed extra is still checked
            rc.check_frozen()
        lines = "\n".join(f"- `{p}` sha256 `{'0' * 64}`" for p in rc.freeze_files())
        plan.write_text(f"# plan\n## Addendum 1: freeze\n{lines}\n- plan text frozen at commit `abc1234`\n", encoding="utf-8")
        with pytest.raises(SystemExit, match="changed or missing"):
            rc.check_frozen()
        plan.write_text("# plan\n## Addendum 1: freeze\n- `scripts/rep_stats.py` sha256 `" + "0" * 64 + "`\n",
                        encoding="utf-8")
        with pytest.raises(SystemExit, match="does not freeze"):
            rc.check_frozen()
        a = rc.addendum(f"## Addendum 1\n{lines}\n- plan text frozen at commit `abc1234`\n")
        assert set(a["files"]) == set(rc.freeze_files()) and a["commit"] == "abc1234"


@needs_tasks
def test_freeze_list_covers_plan_section_7():
    fz = rc.freeze_files()
    for p in ("configs/rep_select.csv", "configs/rep_train.csv", "configs/rep_test_p205_cut.csv", "configs/st_pair.csv",
              "scripts/rep_stats.py", "scripts/rep_trim.py", "scripts/hfad_rep_to_npz.py", *rc.tasks_scripts(),
              "results/analysis_hfad_rep/identity/p205_same_sign.csv",
              "results/analysis_hfad_rep/identity/tasks_identity_verdicts.csv",
              "configs/experiments/rep/rep_grid.yaml", "tests/test_rep.py", "configs/paksign_test.csv",
              f"data/landmarks/{rc.P205_DIR}/manifest.csv", "kaggle_upload/rumooz-psl-landmarks/parts_manifest.json"):
        assert p in fz, p
    assert sum(p.startswith(f"data/landmarks/{rc.P205_DIR}/pk-hfad-1_") for p in fz) == 100
    assert sum(p.startswith("data/landmarks/tasks/") for p in fz) == len([p for p in rc.data_files_used()
                                                                          if p.startswith("tasks/")])
    assert len([p for p in fz if "/st_grid/" in p]) == 3 * 6 * 7
    assert all((rc.ROOT / p).is_file() for p in fz if "/st_grid/" in p)
    for d in ("models/mediapipe/", "data/external/hfad_replications/person205_front_raw/", "data/qc/hfad_rep/trim/"):
        assert any(p.startswith(d) for p in fz), d
    assert len(fz) == len(set(fz))


def test_paksign_plan_needs_addendum_6_pointing_here():
    ok = rc.paksign_addendum_ok
    assert ok("## Addendum 5: x\n- y\n## Addendum 6: sixth use\n- see `docs/ml/HFAD_REP_PLAN.md`\n")
    assert not ok("## Addendum 5: fifth use\n- see `docs/ml/HFAD_REP_PLAN.md`\n")
    assert not ok("## Addendum 6: other\n- x\n## Addendum 7\n- HFAD_REP_PLAN\n")


def test_code_commit_check():
    assert rc.code_commit_problems("abc1234-dirty", {}) and rc.code_commit_problems("?", {})
    head = __import__("subprocess").check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    p = "scripts/st_stats.py"                                          # tracked and frozen by the Spreadthesign plan
    assert rc.code_commit_problems(head, {p: rc.text_sha256(ROOT / p)}) == []
    assert rc.code_commit_problems(head, {p: "0" * 64})


def test_extra_train_hash_formula_matches_load_extra_train(tmp_path):
    pytest.importorskip("torch")
    from rumooz_ml.dataset import LoaderConfig
    from rumooz_ml.extra_train import load_extra_train
    from rumooz_ml.landmarks_io import save_clip_v2

    rs = _script("rep_stats")
    lm = tmp_path / "lm"
    out = []
    for i, n in enumerate(("pk-hfad-1_a.npz", "pk-hfad-1_b.npz")):
        a = np.random.default_rng(i).uniform(0.3, 0.7, size=(10 + i, 543, 3)).astype(np.float32)
        save_clip_v2(lm / rc.P205_DIR / n, a, {"width": 1080, "height": 1920, "fps": 30.0}, t_ms=np.arange(10 + i) * 33.0)
        out.append([str(i + 1), "w", f"{rc.P205_DIR}/{n}", "1", "8", "person205"])
    lst = tmp_path / "list.csv"
    with open(lst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["word_id", "english_label", "npz_path", "start_frame", "end_frame", "signer"])
        w.writerows(out)
    got = load_extra_train({"name": "rep_train", "kind": "pairs_csv", "pairs_csv": str(lst)}, tmp_path, lm,
                           LoaderConfig(), log=lambda m: None)["hash"]
    sizes = [(Path(r[2]).name, (lm / r[2]).stat().st_size) for r in out]
    assert rs.pairs_csv_hash("rep_train", lst.read_bytes(), sizes) == got


# --------------------------------------------------------------------- Kaggle (folders only, nothing uploaded)

def test_kernel_metadata(tmp_path):
    kk = _script("rep_kaggle_kernels")
    kk.main(["--user", "alifsayali", "--no-data", "--out", str(tmp_path)])
    meta = json.loads((tmp_path / "alifsayali/rumooz-rep-ft/kernel-metadata.json").read_text())
    assert meta["is_private"] and meta["enable_gpu"] and meta["id"] == "alifsayali/rumooz-rep-ft"
    assert meta["dataset_sources"] == ["alifsayali/rumooz-code-rep", "alifsayali/rumooz-psl-landmarks",
                                       "alifsayali/rumooz-paksign-data", "alifsayali/rumooz-rep-data",
                                       "alifsayali/rumooz-fdmse-ckpts"]
    code = (tmp_path / "alifsayali/rumooz-rep-ft" / meta["code_file"]).read_text(encoding="utf-8")
    assert "scripts/rep_kaggle_run.py" in code and "configs/experiments/rep/rep_grid.yaml" in code
    assert "HARD_STOP_H = 7.0" in code and "'--workers', '4'" in code and "[resume]" in code


def test_run_step_places_by_relative_path_and_refuses_bad_files(tmp_path, monkeypatch):
    run = _script("rep_kaggle_run")
    src = tmp_path / "data"
    src.mkdir()
    rows = []
    for rel in ("hfad_rep/person205_front/pk-hfad-1_a.npz", "tasks/hfad/pk-hfad-1_a.npz",
                "tasks/psl_dictionary/3-airport/162-airplane.npz"):
        (src / rel.replace("/", "__")).write_bytes(rel.encode())
        rows.append({"flat": rel.replace("/", "__"), "rel_path": rel, "role": "data",
                     "sha256": rc.file_sha256(src / rel.replace("/", "__"))})
    lmk = tmp_path / "lmk"
    assert run.place_rep_data(src, rows, lmk) == 3
    assert (lmk / "hfad_rep/person205_front/pk-hfad-1_a.npz").read_bytes() != (lmk / "tasks/hfad/pk-hfad-1_a.npz").read_bytes()
    with pytest.raises(run.ks.SetupError, match="overwrite"):
        run.place_rep_data(src, rows, lmk)
    monkeypatch.setattr(rc, "data_files_used", lambda: [r["rel_path"] for r in rows])
    monkeypatch.setattr(rc, "test_paths", lambda: {"x": [rows[0]["rel_path"]]})
    monkeypatch.setattr(rc, "EXPECTED_N", {"x": 1})
    monkeypatch.setattr(rc, "ARMS", {"a": (0, "n", "p")})
    monkeypatch.setattr(rc, "list_paths", lambda a: [rows[2]["rel_path"]])
    assert run.verify_all(rows, lmk, ROOT) == {"x": 1}
    (lmk / rows[1]["rel_path"]).write_bytes(b"changed")
    with pytest.raises(run.ks.SetupError, match="SHA-256"):
        run.verify_all(rows, lmk, ROOT)
    (lmk / rows[1]["rel_path"]).write_bytes(rows[1]["rel_path"].encode())
    monkeypatch.setattr(rc, "EXPECTED_N", {"x": 2})
    with pytest.raises(run.ks.SetupError, match="the plan says 2"):
        run.verify_all(rows, lmk, ROOT)


@needs_tasks
@pytest.mark.skipif(not (LM / rc.P205_DIR).is_dir(), reason="needs the person205 and Tasks landmarks")
def test_rep_data_staging(tmp_path):
    kk = _script("rep_kaggle_kernels")
    data = kk.build_rep_data("alifsayali", tmp_path / "rumooz-rep-data")
    man = list(csv.DictReader(open(data / kk.MANIFEST, encoding="utf-8")))
    files = sorted(p.name for p in data.iterdir() if p.suffix == ".npz")
    dat = [r for r in man if r["role"] == "data"]
    assert sorted(r["flat"] for r in dat) == files and len(files) == len(rc.data_files_used())
    assert {r["rel_path"] for r in dat} == set(rc.data_files_used())
    assert all(rc.file_sha256(data / r["flat"]) == rc.file_sha256(LM / r["rel_path"]) == r["sha256"] for r in dat)
    assert not [p for p in data.iterdir() if p.suffix in (".mp4", ".png")]
    ver = {r["rel_path"] for r in man if r["role"] == "verify"}
    assert set(rc.test_paths()["hfad"]) | set(rc.test_paths()["hassan"]) | set(rc.test_paths()["paksign"]) <= ver
    assert Counter(r["source"] for r in man if r["role"] == "verify")["rumooz-paksign-data"] == 41 + 273
