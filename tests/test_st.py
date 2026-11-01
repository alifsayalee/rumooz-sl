"""Spreadthesign plan (docs/ml/SPREADTHESIGN_FT_PLAN.md §7.6): the 4 frozen lists (counts, the grid's own dictionary
takes, ST rows only where use = yes, mix = pair on the non-ST words, no test clip), the grid (= the FDMSE grid apart
from the allowed keys, distinct extra-list names, no PakSign in training), the scorer scripts/st_stats.py on FAKE
grids (no model is run on any test set here) and the Kaggle builders (folders only, nothing uploaded)."""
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
EXP = ROOT / "configs" / "experiments"
GRID = EXP / "st" / "st_grid.yaml"
LM = ROOT / "data" / "landmarks"
J, J2 = "joint_stgcn/joint_stgcn.ckpt", "j2_stgcn/j2_stgcn.ckpt"
LIST_OF = {"dup": ("st_dup", "configs/st_dup_takes.csv"), "st": ("st_train", "configs/st_train.csv"),
           "pair": ("st_pair", "configs/st_pair.csv"), "mix": ("st_mix", "configs/st_mix.csv")}
TESTS = ("hfad", "hassan", "paksign")


def rows(name: str) -> list[dict]:
    with open(ROOT / "configs" / name, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if (r.get("word_id") or "").strip()]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _by_word(rs: list[dict]) -> dict[str, list[dict]]:
    out = {}
    for r in rs:
        out.setdefault(r["word_id"], []).append(r)
    return out


SEL = {r["word_id"]: r for r in rows("spreadthesign_select.csv")}
L = {k: rows(Path(p).name) for k, (_, p) in LIST_OF.items()}
KEY = ("npz_path", "start_frame", "end_frame")


def _k(r: dict) -> tuple:
    return tuple(str(r[k]) for k in KEY)


# --------------------------------------------------------------------- lists

def test_lists_have_the_stated_counts():
    assert len(SEL) == 100 and Counter(r["use"] for r in SEL.values()) == {"yes": 97, "no": 3}
    assert Counter(r["sign_check"] for r in SEL.values()) == {"same": 73, "variant": 24, "none": 3}
    assert {SEL[w]["english_label"] for w in SEL if SEL[w]["use"] == "no"} == {"Urdu", "brother", "day"}
    assert [len(L[k]) for k in ("dup", "st", "pair", "mix")] == [100, 100, 200, 200]
    for k, n in (("dup", 1), ("st", 1), ("pair", 2), ("mix", 2)):
        bw = _by_word(L[k])
        assert set(bw) == set(SEL) and all(len(v) == n for v in bw.values()), k
    pair = _by_word(L["pair"])
    dedup = sorted(SEL[w]["english_label"] for w, v in pair.items() if _k(v[0]) == _k(v[1]))
    assert dedup == sorted(["Four", "Good", "House", "See", "Six", "Start", "Tomorrow", "Week", "do"])


def test_st_rows_only_where_use_is_yes():
    for k in ("dup", "pair"):
        assert all(r["npz_path"].startswith("psl_dictionary/") and r["signer"] == "dictionary" for r in L[k]), k
    dup = {r["word_id"]: r for r in L["dup"]}
    for k in ("st", "mix"):
        st_rows = [r for r in L[k] if not r["npz_path"].startswith("psl_dictionary/")]
        assert len(st_rows) == 97 and {r["word_id"] for r in st_rows} == {w for w in SEL if SEL[w]["use"] == "yes"}, k
        for r in st_rows:
            s = SEL[r["word_id"]]
            assert r["npz_path"].startswith("spreadthesign/clips/") and _k(r) == _k(s) and r["signer"] == s["signer"]
            assert int(s["start_frame"]) <= int(s["end_frame"])
    for r in L["st"]:
        if SEL[r["word_id"]]["use"] == "no":
            assert r == dup[r["word_id"]]                    # the 3 non-ST words: take 1 again (as dup)


def test_mix_equals_pair_on_non_st_words_and_take_1_is_dup():
    pair, mix, dup = _by_word(L["pair"]), _by_word(L["mix"]), {r["word_id"]: r for r in L["dup"]}
    st = {r["word_id"]: r for r in L["st"]}
    for w in SEL:
        assert pair[w][0] == dup[w] == mix[w][0]           # take 1 fixed, the same in every arm
        if SEL[w]["use"] == "yes":
            assert mix[w][1] == st[w]                         # take 1 + the cut ST clip
        else:
            assert mix[w] == pair[w]


@pytest.mark.skipif(not (LM / "psl_dictionary").is_dir(), reason="needs the dictionary landmarks")
def test_dup_and_pair_takes_are_the_grids_own():
    takes = _script("st_make_sets").grid_takes()         # the grid's splitter, overrides and dedupe; asserts seeds 0-2
    pair = _by_word(L["pair"])
    for w, t in takes.items():
        want = [_k(x) for x in t] if len(t) == 2 else [_k(t[0])] * 2
        assert [_k(r) for r in pair[w]] == want, w


def test_no_test_clip_in_any_list():
    sst = _script("st_stats")
    tp = sst.test_paths()
    assert [len(tp[t]) for t in ("hfad", "hassan", "paksign")] == [100, 41, 273]
    names = {Path(p).name for ps in tp.values() for p in ps}
    for k, rs in L.items():
        paths = {sst.rel_npz(r["npz_path"]) for r in rs}
        assert not paths & set().union(*tp.values()), k      # by full relative path (review L7)
        assert not {Path(p).name for p in paths} & names, k   # and by file name
        assert all(p.startswith(("psl_dictionary/", "spreadthesign/clips/")) for p in paths), k
    sst.check_lists()


# --------------------------------------------------------------------- grid

def test_grid_is_the_fdmse_grid_apart_from_the_allowed_keys():
    g = yaml.safe_load(GRID.read_text(encoding="utf-8"))
    f = yaml.safe_load((EXP / "fdmse" / "fdmse_grid.yaml").read_text(encoding="utf-8"))
    assert g["name"] == "st_grid" and g["paths"].pop("out_dir") == "results/st_grid"
    f["paths"].pop("out_dir")
    for k in set(g) | set(f):
        if k not in ("name", "conditions", "shots", "seeds"):
            assert g[k] == f[k], k
    assert g["shots"] == [0, 2] and g["seeds"] == [0, 1, 2, 3, 4, 5]
    assert list(g["conditions"]) == ["ctrl", "dup", "st", "pair", "mix"]
    base = dict(f["conditions"]["j_C"])
    base.pop("ckpt"), base.pop("shots")
    ckpts = set()
    for name, c in g["conditions"].items():
        c = dict(c)
        ckpts.add(c.pop("ckpt"))
        assert c.pop("shots") == ([2] if name in ("ctrl", "dup", "st") else [0]), name
        x = c.pop("extra_train", None)
        assert c == base, name
        if name == "ctrl":
            assert x is None
        else:
            assert x["kind"] == "pairs_csv" and (x["name"], x["pairs_csv"]) == LIST_OF[name], name
    assert len(ckpts) == 1 and ckpts <= {J, J2}                # J or J2 (FDMSE decides), the same in every arm
    names = [c["extra_train"]["name"] for c in g["conditions"].values() if "extra_train" in c]
    assert len(names) == len(set(names)) == 4                 # train_grid caches extra lists by name (review M6)


def test_grid_passes_the_paksign_guards():
    g = yaml.safe_load(GRID.read_text(encoding="utf-8"))
    assert GRID not in set(EXP.glob("*.yaml"))                 # the frozen PakSign guard's glob does not see it ...
    rest = {k: v for k, v in g.items() if k != "eval"}
    assert "paksign" not in json.dumps(rest).lower()           # ... and outside eval it would pass that guard anyway
    assert [x["name"] for x in g["eval"]["extra_test_sets"]] == ["paksign", "hassan"]   # PakSign: a test set only
    sys.path.insert(0, str(ROOT / "tests"))
    pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from test_fdmse import test_no_config_anywhere_trains_on_paksign

    test_no_config_anywhere_trains_on_paksign()               # the recursive guard (covers configs/experiments/st/)


def test_shots_zero_draws_no_dictionary_take():
    from rumooz_ml.dataset import select_shots

    pool = [SimpleNamespace(word_id=w, variant=0, stats={}, npz=Path(f"{w}-{t}.npz")) for w in "ab" for t in (1, 2)]
    for seed in range(3):
        assert select_shots(pool, 0, seed, dedupe_duplicate_takes=True, extra_variants="all_only") == []
        assert len(select_shots(pool, 2, seed, dedupe_duplicate_takes=True, extra_variants="all_only")) == 4


# --------------------------------------------------------------------- scorer on fake grids

def _test_rows() -> dict[str, list[dict]]:
    hfad = [{"word_id": r["word_id"], "english_label": r["english_label"],
             "npz": Path(r["hfad_path"]).with_suffix(".npz").name} for r in rows("test_pairs_100.csv")]
    return {"hfad": hfad, **{t: [{"word_id": r["word_id"], "english_label": r["english_label"],
                                  "npz": Path(r["npz_path"]).name} for r in rows(f)]
                             for t, f in (("hassan", "hassan_test_pairs.csv"), ("paksign", "paksign_test.csv"))}}


def _fake_landmarks(root: Path) -> Path:
    """Dummy files at every list path (the scorer's extra_train_hash check only reads names and sizes)."""
    for rs in L.values():
        for r in rs:
            p = root / r["npz_path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x" * (len(p.name) + 7))
    return root


def _fake_grid(d: Path, sst, lm: Path, good=None, ckpt=J, noise=0.3):
    """30 fake runs: logits = shared noise (per seed and test set) + arm noise + good[arm] on the true class."""
    good = good or {}
    d.mkdir(parents=True, exist_ok=True)
    classes = [r["word_id"] for r in rows("test_pairs_100.csv")]
    cid = {c: i for i, c in enumerate(classes)}
    tr = _test_rows()
    hashes = {a: sorted(sst.list_hashes(a, lm, d / "none.json"))[0] for a in LIST_OF}
    n_main = len(sst.dictionary_takes())
    for ai, arm in enumerate(sst.ARMS):
        for s in sst.SEEDS:
            stem = f"{arm}__shots-{sst.SHOTS[arm]}__seed-{s}"
            exp = sst.expected_train(arm)
            rec = {"condition": arm, "shots": str(sst.SHOTS[arm]), "seed": s, "spec": {"ckpt": ckpt},
                   "class_order": classes, "train_clips": [f"{Path(p).name}#1" for p in exp], "n_train": len(exp)}
            if arm in LIST_OF:
                rec.update(extra_train_name=LIST_OF[arm][0], n_train_main=n_main if sst.SHOTS[arm] == 2 else 0,
                           n_extra_train=len(L[arm]), extra_train_hash=hashes[arm])
            (d / f"{stem}.json").write_text(json.dumps(rec), encoding="utf-8")
            for ti, t in enumerate(TESTS):
                base = np.random.default_rng(100 * s + ti).normal(size=(len(tr[t]), 100))
                lg = base + noise * np.random.default_rng(1000 + 100 * s + 10 * ti + ai).normal(size=base.shape)
                for i, r in enumerate(tr[t]):
                    lg[i, cid[r["word_id"]]] += good.get(arm, 1.0)
                np.save(d / f"{stem}{sst.SUFFIX[t]}__logits.npy", lg.astype(np.float32))
                with open(d / f"{stem}{sst.SUFFIX[t]}__pred.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["word_id", "label", "npz", "correct_top1", "top5_pred_word_ids"])
                    for r in tr[t]:
                        w.writerow([r["word_id"], r["english_label"], r["npz"], 0, ""])
    return d


def _fake_ref(grid: Path, ref: Path, cond: str = "pak_ctrl") -> Path:
    """The checkpoint's saved runs = copies of the fake ctrl seeds 0-2 (an exact reproduction)."""
    ref.mkdir(parents=True, exist_ok=True)
    for f in grid.glob("ctrl__shots-2__seed-[012]*"):
        shutil.copy2(f, ref / f.name.replace("ctrl__", f"{cond}__", 1))
    return ref


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    sst = _script("st_stats")
    tmp = tmp_path_factory.mktemp("st")
    lm = _fake_landmarks(tmp / "lm")
    grid = _fake_grid(tmp / "helped", sst, lm, good={"st": 2.5, "mix": 1.0})
    return SimpleNamespace(sst=sst, tmp=tmp, lm=lm, grid=grid, ref=_fake_ref(grid, tmp / "ref"))


def _run(fake, grid, out, ref=None, **kw):
    return fake.sst.run(grid, out, ref_grid=ref or fake.ref, check_freeze=False, lm_root=fake.lm,
                        kaggle_manifest=fake.tmp / "none.json", **kw)


def test_scorer_on_a_fake_grid_where_st_helps(fake):
    res = _run(fake, fake.grid, fake.tmp / "out")
    assert res["reproduced"] and res["checkpoint"] == "J"
    assert res["q1"] == "HELPED" and res["q1_contrast"]["d"] > 0.1
    assert all(x["d"] > 0 for x in res["q1_contrast"]["t"].values())
    assert res["q2"] == "UNCLEAR" and abs(res["q2_contrast"]["d"]) < 0.03
    assert res["product"] is True and not any(h["harm"] for h in res["harm_top1"].values())
    c = res["q1_contrast"]
    assert c["se"] ** 2 >= c["se_boot"] ** 2 + fake.sst.FLOOR / 6 - 1e-12      # the seed-noise floor applies
    text = (fake.tmp / "out" / "ST.md").read_text(encoding="utf-8")
    for s in ("Reproduction gate", "identical", "**Q1: HELPED**", "same-sign flag", "Per person", "without an ST clip"):
        assert s in text, s
    assert (fake.tmp / "out" / "levels.csv").is_file()


def test_scorer_reads_unclear_without_an_effect_and_hurt_with_a_loss(fake):
    sst = fake.sst
    res = _run(fake, _fake_grid(fake.tmp / "null", sst, fake.lm), fake.tmp / "out_null",
               ref=_fake_ref(fake.tmp / "null", fake.tmp / "ref_null"))
    assert res["q1"] == "UNCLEAR" and res["q2"] == "UNCLEAR" and res["product"] is False
    res = _run(fake, _fake_grid(fake.tmp / "hurt", sst, fake.lm, good={"st": 0.0}), fake.tmp / "out_hurt",
               ref=_fake_ref(fake.tmp / "hurt", fake.tmp / "ref_hurt"))
    assert res["q1"] == "HURT" and res["product"] is False and any(h["harm"] for h in res["harm_top1"].values())


def test_decision_rule_needs_two_of_three_and_no_clearly_opposite_set():
    sst = _script("st_stats")
    t = lambda *ds: {k: {"d": d, "se": 0.01} for k, d in zip(TESTS, ds)}  # noqa: E731
    assert sst.decide({"d": 0.05, "se": 0.01, "t": t(0.05, 0.05, 0.05)}) == "HELPED"
    assert sst.decide({"d": 0.05, "se": 0.01, "t": t(0.15, -0.001, -0.001)}) == "UNCLEAR"    # 1 of 3 above 0
    assert sst.decide({"d": 0.05, "se": 0.01, "t": t(0.1, 0.1, -0.05)}) == "UNCLEAR"         # one clearly negative
    assert sst.decide({"d": -0.05, "se": 0.01, "t": t(-0.05, -0.05, 0.0)}) == "HURT"
    assert sst.decide({"d": -0.05, "se": 0.01, "t": t(-0.1, -0.1, 0.05)}) == "UNCLEAR"       # one clearly positive
    assert sst.decide({"d": 0.01, "se": 0.01, "t": t(0.05, 0.05, 0.05)}) == "UNCLEAR"        # d below 1.645 SE


def test_seed_noise_floor_is_a_maximum(fake, monkeypatch):
    """With a floor far above the grid's seed variance, the summary SE must use the floor (max, not min)."""
    monkeypatch.setattr(fake.sst, "FLOOR", 1.0)
    c = _run(fake, fake.grid, fake.tmp / "o_floor")["q1_contrast"]
    assert c["seed_var"] < 1.0
    assert abs(c["se"] ** 2 - (c["se_boot"] ** 2 + 1.0 / len(fake.sst.SEEDS))) < 1e-9
    for x in c["t"].values():                                    # per test set: var / 6, no floor
        assert abs(x["se"] ** 2 - (x["se_boot"] ** 2 + x["seed_var"] / len(fake.sst.SEEDS))) < 1e-9


def _copy(fake, name):
    d = fake.tmp / name
    shutil.copytree(fake.grid, d)
    return d


def test_scorer_refuses_a_wrong_list_hash_or_a_test_clip_in_training(fake):
    d = _copy(fake, "badhash")
    f = d / "st__shots-2__seed-3.json"
    rec = json.loads(f.read_text())
    rec["extra_train_hash"] = "0" * 12
    f.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="extra_train_hash"):
        _run(fake, d, fake.tmp / "o1")
    d = _copy(fake, "leak")
    f = d / "mix__shots-0__seed-1.json"
    rec = json.loads(f.read_text())
    rec["train_clips"][-1] = f"{Path(rows('paksign_test.csv')[0]['npz_path']).name}#1"
    f.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="other than its frozen lists"):
        _run(fake, d, fake.tmp / "o2")
    d = _copy(fake, "count")
    f = d / "pair__shots-0__seed-0.json"
    rec = json.loads(f.read_text())
    rec["n_train_main"] = 191                                   # a k-shot draw on top of the list: not shots 0
    f.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="counts"):
        _run(fake, d, fake.tmp / "o3")


def test_scorer_refuses_non_finite_logits_and_runs_with_other_settings(fake):
    d = _copy(fake, "nan")
    f = d / "st__shots-2__seed-4__hassan__logits.npy"
    lg = np.load(f)
    lg[3] = np.nan                                              # a NaN row would otherwise rank the true word first
    np.save(f, lg)
    with pytest.raises(SystemExit, match="non-finite"):
        _run(fake, d, fake.tmp / "o_nan")
    d = _copy(fake, "settings")
    f = d / "dup__shots-2__seed-5.json"
    rec = json.loads(f.read_text())
    rec["train_cfg"] = {"epochs": 1}                            # e.g. a hand-merged output from another session
    f.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="differs from .* in \\['train_cfg'\\]"):
        _run(fake, d, fake.tmp / "o_set")
    assert _run(fake, fake.grid, fake.tmp / "o_ties")["ties"] == {"rows": 5 * 6 * 414, "ties": 0}


def test_reproduction_gate_stops_on_any_difference(fake):
    ref = fake.tmp / "ref_bad"
    shutil.copytree(fake.ref, ref)
    f = ref / "pak_ctrl__shots-2__seed-2__hassan__logits.npy"
    lg = np.load(f)
    lg[0, 0] += 1e-6
    np.save(f, lg)
    with pytest.raises(SystemExit, match="does not reproduce"):
        _run(fake, fake.grid, fake.tmp / "o4", ref=ref)
    assert "STOPPED" in (fake.tmp / "o4" / "ST.md").read_text(encoding="utf-8")
    assert "hassan logits" in (fake.tmp / "o4" / "ST.md").read_text(encoding="utf-8")
    ref = fake.tmp / "ref_missing"
    shutil.copytree(fake.ref, ref)
    (ref / "pak_ctrl__shots-2__seed-1__paksign__logits.npy").unlink()
    with pytest.raises(SystemExit, match="does not reproduce"):  # a clean refusal, not a FileNotFoundError
        _run(fake, fake.grid, fake.tmp / "o5", ref=ref)
    assert "not found" in (fake.tmp / "o5" / "ST.md").read_text(encoding="utf-8")


def test_scorer_refuses_without_addendum_1(tmp_path, monkeypatch):
    sst = _script("st_stats")
    plan = tmp_path / "plan.md"
    plan.write_text("# plan\n## 1. Questions\n", encoding="utf-8")   # a plan not frozen yet (the real one is, later)
    monkeypatch.setattr(sst, "PLAN", plan)
    with pytest.raises(SystemExit, match="no Addendum 1"):
        sst.run(tmp_path, tmp_path / "out")
    lines = "\n".join(f"- `{p}` sha256 `{'0' * 64}`" for p in sst.freeze_files())
    plan.write_text(f"# plan\n## Addendum 1: freeze\n{lines}\n- plan text frozen at commit `abc1234`\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="changed or missing"):
        sst.check_frozen(None)
    plan.write_text("# plan\n## Addendum 1: freeze\n- `scripts/st_stats.py` sha256 `" + "0" * 64 + "`\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="does not freeze"):
        sst.check_frozen(None)
    files, _, commit = sst.addenda(f"## Addendum 1\n{lines}\n- plan text frozen at commit `abc1234`\n")
    assert set(files) == set(sst.freeze_files()) and commit == "abc1234"
    fz = sst.freeze_files()
    assert "scripts/st_stats.py" in fz and "tests/test_st.py" in fz and "configs/experiments/st/st_grid.yaml" in fz
    assert sum(p.startswith("data/landmarks/spreadthesign/clips/") for p in fz) == 97
    assert sum(p.startswith("data/qc/spreadthesign/") for p in fz) == 12
    for p in ("configs/paksign_test.csv", "configs/hassan_test_subsets.json",
              "kaggle_upload/rumooz-psl-landmarks/parts_manifest.json"):   # other scorer inputs (review, 1 Nov)
        assert p in fz, p
    ref = [p for p in fz if "/pak_ctrl__shots-2__seed-" in p]          # J's reproduction reference runs
    assert len(ref) == 3 * 7 and all((sst.ROOT / p).is_file() for p in ref)


def test_paksign_plan_needs_addendum_5_pointing_here():
    sst = _script("st_stats")
    ok = sst.paksign_addendum_ok
    assert ok("## Addendum 4: look-back\n- x\n## Addendum 5: fifth use\n- see `docs/ml/SPREADTHESIGN_FT_PLAN.md`\n")
    assert not ok("## Addendum 4: fourth use\n- see `docs/ml/SPREADTHESIGN_FT_PLAN.md`\n")          # wrong number
    assert not ok("## Addendum 5: other\n- x\n## Addendum 6\n- SPREADTHESIGN_FT_PLAN\n")            # not in Addendum 5


def test_extra_train_hash_formula_matches_load_extra_train(tmp_path):
    pytest.importorskip("torch")
    from rumooz_ml.dataset import LoaderConfig
    from rumooz_ml.extra_train import load_extra_train
    from rumooz_ml.landmarks_io import save_clip_v2

    sst = _script("st_stats")
    lm = tmp_path / "lm"
    out = []
    for i, n in enumerate(("1_a.npz", "2_b.npz")):
        a = np.random.default_rng(i).uniform(0.3, 0.7, size=(10 + i, 543, 3)).astype(np.float32)
        save_clip_v2(lm / "spreadthesign/clips" / n, a, {"width": 320, "height": 240, "fps": 25.0},
                     t_ms=np.arange(10 + i) * 40.0)
        out.append([str(i + 1), "w", f"spreadthesign/clips/{n}", "1", "8", "st_man"])
    lst = tmp_path / "list.csv"
    with open(lst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["word_id", "english_label", "npz_path", "start_frame", "end_frame", "signer"])
        w.writerows(out)
    got = load_extra_train({"name": "x", "kind": "pairs_csv", "pairs_csv": str(lst)}, tmp_path, lm, LoaderConfig(),
                           log=lambda m: None)["hash"]
    sizes = [(Path(r[2]).name, (lm / r[2]).stat().st_size) for r in out]
    assert sst.pairs_csv_hash("x", lst.read_bytes(), sizes) == got


PAK_DUP = ROOT / "results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_dup__shots-2__seed-0.json"


KAGGLE_MAN = ROOT / "kaggle_upload/rumooz-psl-landmarks/parts_manifest.json"


@pytest.mark.skipif(not PAK_DUP.is_file() or not KAGGLE_MAN.is_file(),
                    reason="needs the saved PakSign Version B run and the Kaggle landmark manifest")
def test_hash_candidates_include_a_real_kaggle_run():
    """The saved pak_dup run (Kaggle, CRLF code copy, face-stripped dictionary npz) has one of the hashes the
    scorer's candidate rule gives for its list."""
    sst = _script("st_stats")
    raw = (ROOT / "configs/paksign_dup_takes.csv").read_bytes().replace(b"\r\n", b"\n")
    kag = sst._sizes_from_manifest(KAGGLE_MAN)
    paths = [sst.rel_npz(r["npz_path"]) for r in rows("paksign_dup_takes.csv")]
    cands = {sst.pairs_csv_hash("pak_dup", body, [(Path(p).name, kag[p]) for p in paths])
             for body in (raw, raw.replace(b"\n", b"\r\n"))}
    assert json.loads(PAK_DUP.read_text())["extra_train_hash"] in cands


# --------------------------------------------------------------------- Kaggle (folders only)

@pytest.mark.skipif(not (LM / "spreadthesign/clips").is_dir(), reason="needs the Spreadthesign landmarks")
def test_kernel_and_st_data_folders(tmp_path):
    kk = _script("st_kaggle_kernels")
    kk.main(["--user", "alifsayali", "--ckpt-source", "dataset:alifsayali/some-j-checkpoint", "--out", str(tmp_path)])
    meta = json.loads((tmp_path / "alifsayali/rumooz-st-ft/kernel-metadata.json").read_text())
    assert meta["is_private"] and meta["enable_gpu"] and meta["id"] == "alifsayali/rumooz-st-ft"
    assert meta["dataset_sources"] == ["alifsayali/rumooz-code-st", "alifsayali/rumooz-psl-landmarks",
                                       "alifsayali/rumooz-paksign-data", "alifsayali/rumooz-st-data",
                                       "alifsayali/some-j-checkpoint"]
    code = (tmp_path / "alifsayali/rumooz-st-ft" / meta["code_file"]).read_text(encoding="utf-8")
    assert "scripts/st_kaggle_run.py" in code and "configs/experiments/st/st_grid.yaml" in code
    data = tmp_path / "rumooz-st-data"
    npz = sorted(data.glob("*.npz"))
    assert len(npz) == 97 and sorted(p.name for p in data.iterdir() if p.suffix != ".npz") == \
        ["dataset-metadata.json", "st_clips_used.csv"]
    assert not [p for p in data.iterdir() if p.name.startswith("P") or p.suffix in (".mp4", ".png")]
    marker = list(csv.DictReader(open(data / "st_clips_used.csv", encoding="utf-8")))
    assert len(marker) == 97 and all(kk.sha256_file(data / r["npz"]) == kk.sha256_file(LM / "spreadthesign/clips" /
                                                                                         r["npz"]) == r["sha256"]
                                     for r in marker)
    # the run step: places exactly the list clips under <landmarks_root>/spreadthesign/clips/, checking sha256
    run = _script("st_kaggle_run")
    assert run.grid_checkpoint(GRID) == "joint_stgcn"
    inp = tmp_path / "input"
    shutil.copytree(data, inp / "rumooz-st-data")
    assert run.place_st_clips(inp, tmp_path / "lmk", ROOT) == 97
    assert len(list((tmp_path / "lmk/spreadthesign/clips").glob("*.npz"))) == 97
    first = sorted((inp / "rumooz-st-data").glob("*.npz"))[0]
    first.write_bytes(first.read_bytes() + b"x")
    with pytest.raises(run.ks.SetupError, match="differ"):
        run.place_st_clips(inp, tmp_path / "lmk2", ROOT)
    first.unlink()
    with pytest.raises(SystemExit):
        run.place_st_clips(inp, tmp_path / "lmk3", ROOT)
