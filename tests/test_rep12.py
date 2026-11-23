"""Tests of the HFAD replication plan's experiment scripts (scripts/rep12_common.py experiment part,
rep12_make_sets.py, rep12_stats.py, rep12_kaggle_run.py, rep12_kaggle_kernels.py). SYNTHETIC signers, lists,
landmark files and grids only, all under pytest's tmp folders; no model, no torch, no real run is opened.
The real configs/test_pairs_100.csv, st_pair.csv, Hassan / PakSign / p205 lists and the person205 grid YAML are read
(never written)."""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rep12_common as rc  # noqa: E402

COPY = ["test_pairs_100.csv", "st_pair.csv", "hassan_test_pairs.csv", "hassan_test_subsets.json", "paksign_test.csv",
        "rep_test_p205.csv", "test_subsets.json", "rep_select.csv", "split_overrides.csv", "extra_variants.csv"]
ROLE_FIELDS = ["person_code", "angle", "u", "role", "rule_role", "identity_group", "written_at_pkt",
               "archive_name_seen", "note"]


def codes(n_test: int, n_train: int, start: int = 300) -> tuple[list[str], list[str]]:
    """Synthetic person codes whose hash rule gives TEST (u < 0.40) or TRAIN."""
    te, tr, k = [], [], start
    while len(te) < n_test or len(tr) < n_train:
        c = f"person{k}"
        (te if rc.role_u(c) < 0.40 else tr).append(c)
        k += 1
    return te[:n_test], tr[:n_train]


def write_roles(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ROLE_FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({"angle": "front", "written_at_pkt": "", "archive_name_seen": "", "note": "", **r})


def write_intake(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rc.INTAKE_FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({"angle": "front", "intake": "READY", "same_as": "", "scored_in_kernel": "no", "note": "", **r})


def role_row(code: str, role: str | None = None, group: str | None = None) -> dict:
    return {"person_code": code, "u": f"{round(rc.role_u(code), 4)}", "role": role or rc.rule_role(code),
            "rule_role": rc.rule_role(code), "identity_group": group or code}


def setup_root(tmp: Path, mp) -> Path:
    """A fake repository root: copies of the fixed input lists; rc's paths point into it."""
    (tmp / "configs").mkdir(parents=True, exist_ok=True)
    for f in COPY:
        shutil.copy2(ROOT / "configs" / f, tmp / "configs" / f)
    mp.setattr(rc, "ROOT", tmp)
    mp.setattr(rc, "RESULTS", tmp / "results" / "analysis_hfad_rep12")
    mp.setattr(rc, "RECORD", {"look": tmp / "configs" / "rep12_sets.json",
                              "stage1": tmp / "configs" / "rep12_stage1_sets.json"})
    mp.setattr(rc, "GRID_YAML", {"look": tmp / "configs" / "experiments" / "rep12" / "rep12_grid.yaml",
                                 "stage1": tmp / "configs" / "experiments" / "rep12" / "rep12_stage1.yaml"})
    return tmp


def world(tmp: Path, mp, n_test: int, n_train: int, p205: bool = True, extra_roles=(), extra_intake=()) -> SimpleNamespace:
    root = setup_root(tmp, mp)
    te, tr = codes(n_test, n_train)
    roles = ([role_row("person205", "TEST")] if p205 else []) + [role_row(c) for c in te + tr] + list(extra_roles)
    intake = ([{"person_code": "person205"}] if p205 else []) + [{"person_code": c} for c in te + tr] + list(extra_intake)
    write_roles(root / "configs" / "rep12_roles.csv", roles)
    write_intake(root / "configs" / "rep12_intake.csv", intake)
    for c in tr:
        write_select(root, c)
    return SimpleNamespace(root=root, test=te, train=tr, roles=root / "configs" / "rep12_roles.csv",
                           intake=root / "configs" / "rep12_intake.csv")


def write_select(root: Path, code: str) -> None:
    rows = [{"word_id": r["word_id"], "english_label": r["english_label"], "hfad_gloss": r["hfad_gloss"],
             "npz_path": f"{rc.FIXED_DIR}/{code}_front/pk-hfad-1_{r['hfad_gloss']}.npz", "signer": code,
             "n_frames": 40, "start_frame": 5, "end_frame": 30} for r in rc.pairs()]
    with open(root / "configs" / f"rep12_select_{code}_front.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def design(w, mode="look"):
    return rc.design(mode, w.roles, w.intake)


# ------------------------------------------------------------------------------------------------ constants

def test_plan_constants():
    assert rc.Z == 1.645 and rc.FLOOR_R2 == 0.000420 and rc.FLOOR_REP == 0.000265
    assert rc.K_CAP == 6 and rc.TEST_SHARE == 0.40 and rc.MIN_HELDOUT == 3 and rc.MIN_TRAIN == 2
    assert rc.N_BOOT == 10000 and rc.BOOT_SEED == 0 and rc.SEEDS == (0, 1, 2, 3, 4, 5)


@pytest.mark.parametrize("K", [2, 3, 4, 5, 6])
def test_rotation_each_seed_once_and_each_rank_used(K):
    ranks = [rc.rank_of_seed(s, K) for s in rc.SEEDS]
    assert ranks == [(s % K) + 1 for s in rc.SEEDS]
    assert set(ranks) == set(range(1, K + 1))
    if K == 6:
        assert ranks == [1, 2, 3, 4, 5, 6]


# ------------------------------------------------------------------------------------------------ design

@pytest.mark.parametrize("n_train,K", [(2, 2), (3, 3), (6, 6), (7, 6)])
def test_design_K_smallest_u_and_runs(tmp_path, monkeypatch, n_train, K):
    w = world(tmp_path, monkeypatch, 2, n_train)
    d = design(w)
    assert d["K"] == K
    us = sorted(rc.role_u(c) for c in w.train)
    assert [t["u"] for t in d["train"]] == [round(u, 6) for u in us[:K]]       # the K smallest u
    assert [t["rank"] for t in d["train"]] == list(range(1, K + 1))
    one = {a: s for a, s in d["runs"].items() if a.startswith(f"one_{K}_r")}
    assert len(one) == K and sorted(s for v in one.values() for s in v) == list(rc.SEEDS)
    for a, seeds in one.items():
        r = int(a.rsplit("_r", 1)[1])
        assert all(rc.rank_of_seed(s, K) == r for s in seeds)
        assert all(d["rotation"][str(s)] == d["train"][r - 1]["code"] for s in seeds)
    assert d["runs"]["ctrl"] == d["runs"][f"dup_{K}"] == d["runs"][f"rep_{K}"] == list(rc.SEEDS)
    assert list(d["test_sets"])[:3] == ["hfad", "paksign", "hassan"] and "p205" in d["test_sets"]
    assert d["m"] == 3 and any(p["seen_before"] for p in d["people"])
    if n_train > K:
        assert any("cap" in n for n in d["notes"])


def test_design_refuses_intake_row_without_roles_row(tmp_path, monkeypatch):
    w = world(tmp_path, monkeypatch, 1, 2, extra_intake=[{"person_code": "person9999"}])
    with pytest.raises(SystemExit, match="no row"):
        design(w)


def test_design_ignores_excluded_and_pending(tmp_path, monkeypatch):
    w = world(tmp_path, monkeypatch, 2, 3)
    rows = list(csv.DictReader(open(w.intake, encoding="utf-8")))
    rows[-1]["intake"] = "EXCLUDED"                     # the last TRAIN signer failed intake
    rows = [r for r in rows if r["person_code"] != w.test[0]]   # a TEST signer has no intake row yet (PENDING)
    write_intake(w.intake, rows)
    d = design(w)
    assert d["K"] == 2 and w.train[-1] not in {t["code"] for t in d["train"]}
    assert all(w.test[0] not in p["members"] for p in d["people"])
    assert any("EXCLUDED" in n for n in d["notes"]) and any("PENDING" in n for n in d["notes"])


def test_design_refuses_wrong_written_role_and_u(tmp_path, monkeypatch):
    w = world(tmp_path, monkeypatch, 1, 2)
    rows = list(csv.DictReader(open(w.roles, encoding="utf-8")))
    bad = [dict(r, role="TRAIN") if r["person_code"] == w.test[0] else r for r in rows]
    write_roles(w.roles, bad)
    with pytest.raises(SystemExit, match="identity-group rule"):
        design(w)
    bad = [dict(r, u="0.1234") if r["person_code"] == w.train[0] else r for r in rows]
    write_roles(w.roles, bad)
    with pytest.raises(SystemExit, match="u "):
        design(w)


def test_identity_groups(tmp_path, monkeypatch):
    """A new signer in person205's group is TEST and joins his person; a TRAIN group same as Hassan is never trained."""
    te, tr = codes(1, 4)
    extra_r = [role_row(tr[3], "TEST", "person205")]
    w = world(tmp_path, monkeypatch, 1, 3, extra_roles=extra_r, extra_intake=[{"person_code": tr[3]}])
    d = design(w)
    p = next(x for x in d["people"] if x["seen_before"])
    assert p["person"] == "person205" and set(p["members"]) == {"person205", tr[3]}
    assert set(p["test_sets"]) == {"p205", f"rep12_{tr[3]}"}
    assert d["m"] == 2                                     # person205's group + one new person
    rows = list(csv.DictReader(open(w.intake, encoding="utf-8")))
    write_intake(w.intake, [dict(r, same_as="hassan") if r["person_code"] == w.train[0] else r for r in rows])
    d = design(w)
    assert w.train[0] not in {t["code"] for t in d["train"]} and d["K"] == 2


def test_minimum_split_test_to_train(tmp_path, monkeypatch):
    """One TRAIN signer, three new TEST signers: the TEST signer with u nearest 0.40 becomes TRAIN (u only)."""
    w = world(tmp_path, monkeypatch, 3, 1)
    d = design(w)
    assert len(d["switches"]) == 1 and d["switches"][0]["from"] == "TEST" and d["switches"][0]["to"] == "TRAIN"
    nearest = max(w.test, key=rc.role_u)                  # TEST u < 0.40: the nearest is the largest
    assert d["switches"][0]["group"] == nearest and d["K"] == 2
    assert nearest in {t["code"] for t in d["train"]}


def test_minimum_split_train_to_test(tmp_path, monkeypatch):
    w = world(tmp_path, monkeypatch, 0, 4)               # person205 only as TEST: no new TEST person
    d = design(w)
    assert d["switches"] == [{"group": min(w.train, key=rc.role_u), "u": round(min(rc.role_u(c) for c in w.train), 6),
                              "from": "TRAIN", "to": "TEST"}]
    assert d["K"] == 3 and d["m"] == 2


def test_minimum_split_never_moves_locked_or_person205_and_can_fail(tmp_path, monkeypatch):
    w = world(tmp_path, monkeypatch, 0, 2)               # 2 TRAIN, no new TEST: a switch would leave 1 TRAIN
    with pytest.raises(SystemExit, match="no look"):
        design(w)
    w = world(tmp_path / "b", monkeypatch, 2, 1)
    rows = list(csv.DictReader(open(w.intake, encoding="utf-8")))
    write_intake(w.intake, [dict(r, scored_in_kernel="yes") if r["person_code"] in w.test else r for r in rows])
    with pytest.raises(SystemExit, match="no look"):     # both TEST signers locked (used in a Stage 1 kernel)
        design(w)


def test_stage1_needs_a_new_test_signer(tmp_path, monkeypatch):
    w = world(tmp_path, monkeypatch, 0, 1)
    with pytest.raises(SystemExit, match="Stage 1"):
        design(w, "stage1")
    w = world(tmp_path / "b", monkeypatch, 1, 1)
    d = design(w, "stage1")
    assert list(d["arms"]) == ["ctrl"] and d["K"] == 0 and d["switches"] == []
    assert "paksign" not in d["test_sets"] and "hassan" not in d["test_sets"] and "p205" in d["test_sets"]


# ------------------------------------------------------------------------------------------------ lists

def test_lists_repeated_rows_and_counts(tmp_path, monkeypatch):
    import rep12_make_sets as ms
    w = world(tmp_path, monkeypatch, 2, 3)
    d = design(w)
    K = d["K"]
    train, tests = ms.build(d)
    dup = train[d["arms"][f"dup_{K}"]["list"]]
    pair = {}
    for r in rc.list_rows("configs/st_pair.csv"):
        pair.setdefault(r["word_id"], []).append(r)
    assert len(dup) == 100 * K
    for j in range(K):                                    # take 1, take 2, take 1
        blk = dup[j * 100:(j + 1) * 100]
        take = 0 if j % 2 == 0 else 1
        assert [(r["npz_path"], r["start_frame"]) for r in blk] == \
               [(pair[x["word_id"]][take]["npz_path"], pair[x["word_id"]][take]["start_frame"]) for x in blk]
    rep = train[d["arms"][f"rep_{K}"]["list"]]
    assert len(rep) == 100 * K and [r["signer"] for r in rep[::100]] == [t["code"] for t in d["train"]]
    assert len({(r["npz_path"], r["start_frame"]) for r in rep}) == 100 * K    # K x 100 distinct clips
    for r in range(1, K + 1):
        one = train[d["arms"][f"one_{K}_r{r}"]["list"]]
        assert len(one) == 100 * K and len({x["npz_path"] for x in one}) == 100
        assert one[:100] * K == one and {x["signer"] for x in one} == {d["train"][r - 1]["code"]}
    ms.write(d)
    n_main = len(rc.dictionary_takes())
    assert n_main == 191                                  # plan §5: 2-shot draw after the duplicate-take rule
    for a, spec in d["arms"].items():
        assert len(rc.expected_train(d, a)) == n_main + (100 * K if spec["list"] else 0)
    assert ms.check(d) == []
    for t, ts in d["test_sets"].items():
        if t.startswith("rep12_"):
            rows = rc.list_rows(ts["csv"])
            assert len(rows) == 100 and all(not r["start_frame"] and not r["end_frame"] for r in rows)
            assert all(r["npz_path"].startswith(f"{rc.FIXED_DIR}/{t[6:]}_front/") for r in rows)


def test_grid_yaml_only_allowed_keys_change(tmp_path, monkeypatch):
    import yaml

    import rep12_make_sets as ms
    w = world(tmp_path, monkeypatch, 2, 2)
    d = design(w)
    g = ms.grid_dict(d)
    r = json.loads(json.dumps(yaml.safe_load(rc.REP_GRID_YAML.read_text(encoding="utf-8"))))
    for k in set(g) | set(r):
        if k not in ("name", "conditions", "eval", "paths"):
            assert g[k] == r[k], k
    assert {k: v for k, v in g["paths"].items() if k != "out_dir"} == {k: v for k, v in r["paths"].items() if k != "out_dir"}
    assert g["conditions"]["ctrl"] == r["conditions"]["ctrl"]
    assert list(g["conditions"]) == list(d["arms"])
    assert {c["ckpt"] for c in g["conditions"].values()} == {rc.CKPT}
    assert [x["name"] for x in g["eval"]["extra_test_sets"]] == list(d["test_sets"])[1:]
    assert yaml.safe_load(ms.grid_text(d)) == g


def test_leak_guard(tmp_path, monkeypatch):
    import rep12_make_sets as ms
    w = world(tmp_path, monkeypatch, 2, 2)
    d = design(w)
    train, tests = ms.build(d)
    tl = {a: train[s["list"]] for a, s in d["arms"].items() if s["list"]}
    assert rc.leak_problems(d, tl, tests) == []
    K = d["K"]
    te = w.test[0]
    for bad in (f"{rc.FIXED_DIR}/{te}_front/pk-hfad-1_x.npz",         # a TEST person's clip
                f"{rc.FIXED_DIR}/{te}_left/pk-hfad-1_x.npz",          # ... any angle
                "hfad_rep/person205_front/pk-hfad-1_x.npz",          # person205 (TEST)
                f"hfad_rep/{w.train[0]}_front/pk-hfad-1_x.npz",      # an unrepaired copy
                "hfad/pk-hfad-1_x.npz",                               # HFAD-old
                tests["hassan"][0]["npz_path"]):                       # a test clip
        t2 = {a: list(v) for a, v in tl.items()}
        t2[f"rep_{K}"] = t2[f"rep_{K}"] + [{"word_id": "1", "npz_path": bad}]
        assert rc.leak_problems(d, t2, tests), bad
    ts2 = dict(tests)                                     # a TRAIN signer in a test list
    ts2[f"rep12_{te}"] = tests[f"rep12_{te}"][:-1] + [{"word_id": "1", "npz_path": tl[f"rep_{K}"][0]["npz_path"]}]
    assert any("not a TEST person" in p for p in rc.leak_problems(d, tl, ts2))
    ts2 = dict(tests, hassan=tests["hassan"][:-1])        # a smaller test set
    assert any("hassan" in p for p in rc.leak_problems(d, tl, ts2))
    tl2 = dict(tl)
    tl2[f"rep_{K}"] = tl[f"rep_{K}"] + tl[f"rep_{K}"][:1]
    assert ms.count_problems(d, {d["arms"][a]["list"]: v for a, v in tl2.items()})   # 100K + 1 rows


def test_select_refusals(tmp_path, monkeypatch):
    w = world(tmp_path, monkeypatch, 1, 2)
    p = w.root / "configs" / f"rep12_select_{w.train[0]}_front.csv"
    txt = p.read_text(encoding="utf-8")
    p.write_text(txt.replace(f"{rc.FIXED_DIR}/", "hfad_rep/", 1), encoding="utf-8")
    with pytest.raises(SystemExit, match="repaired copy"):
        rc.select_rows(w.train[0], "front")
    p.unlink()
    with pytest.raises(SystemExit, match="not found"):
        rc.select_rows(w.train[0], "front")


# ------------------------------------------------------------------------------------------------ synthetic grids

def fake_landmarks(lm: Path, d: dict) -> Path:
    """Tiny placeholder files at every path the hashes need (sizes only are read)."""
    import rep_common as rpc
    need = {r["npz_path"] for t in d["test_sets"] for r in rc.test_rows_of(d, t)}
    need |= {rc.rel_npz(r["npz_path"]) for r in rc.dictionary_takes()}
    for a in d["arms"].values():
        if a["list"]:
            need |= {rc.rel_npz(r["npz_path"]) for r in rc.list_rows(a["list"])}
    for r in rpc.read_rows("configs/test_pairs_100.csv"):
        need.add(rpc.raw_to_rel(r["psl_path"]))
        if r.get("hfad_path"):
            need.add(rpc.raw_to_rel(r["hfad_path"]))
    need |= {rpc.rel_npz(r["npz_path"]) for r in rpc.read_rows("configs/extra_variants.csv")}
    for p in need:
        f = lm / p
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            f.write_bytes(b"x" * (len(f.name) % 17 + 5))
    return lm


def fake_grid(g: Path, d: dict, st, lm: Path, eff=None, noise=0.3, commit="abc1234") -> Path:
    """Synthetic runs of design d: logits = shared noise (per seed and test set) + run noise + 1 + eff[(logical arm,
    test set)] on the true class. Logical arms: ctrl, dup, rep, one."""
    eff = eff or {}
    g.mkdir(parents=True, exist_ok=True)
    classes = [r["word_id"] for r in rc.pairs()]
    cid = {c: i for i, c in enumerate(classes)}
    rows = {t: rc.test_rows_of(d, t) for t in d["test_sets"]}
    hashes = {a: sorted(st.list_hashes(d, a, lm, g / "none.json"))[0] for a in d["arms"] if d["arms"][a]["list"]}
    ts = st.test_hash_candidates(d, lm, g / "none.json")
    dh = sorted(st.rs.data_hash_candidates(lm, g / "none.json"))[0]
    xt = {t: {"n_clips": d["test_sets"][t]["n"], "hash": sorted(ts[t])[0]} for t in d["test_sets"] if t != "hfad"}
    tlist = list(d["test_sets"])
    for ai, (arm, s) in enumerate(rc.run_stems(d)):
        kind = d["arms"][arm]["kind"]
        stem = rc.stem(arm, s)
        exp = rc.expected_train(d, arm)
        rec = {"condition": arm, "shots": "2", "seed": s, "spec": {"ckpt": rc.CKPT}, "class_order": classes,
               "train_clips": [f"{Path(p).name}#1" for p in exp], "n_train": len(exp), "train_cfg": {"epochs": 200},
               "loader_cfg": {"x": 1}, "select_kw": {"d": True}, "data_hash": dh, "git_commit": commit,
               "extra_test_sets": xt, "env": {"python": "3"}, "config_file": "c.yaml", "eval_pad": "none"}
        if d["arms"][arm]["list"]:
            rec.update(extra_train_name=d["arms"][arm]["extra_name"], n_train_main=len(rc.dictionary_takes()),
                       n_extra_train=100 * d["K"], extra_train_hash=hashes[arm])
        for ti, t in enumerate(tlist):
            base = np.random.default_rng(100 * s + ti).normal(size=(len(rows[t]), 100))
            lg = base + noise * np.random.default_rng(10_000 + 1000 * ai + 10 * ti + s).normal(size=base.shape)
            for i, r in enumerate(rows[t]):
                lg[i, cid[r["word_id"]]] += 1.0 + eff.get((kind, t), 0.0)
            lg = lg.astype(np.float32)
            np.save(g / f"{stem}{rc.suffix(t)}__logits.npy", lg)
            y = np.array([cid[r["word_id"]] for r in rows[t]])
            rank = (lg > lg[np.arange(len(y)), y][:, None]).sum(1) + 1
            pre = "" if t == "hfad" else f"_{t}"
            rec.update({f"top1{pre}": float((rank == 1).mean()), f"top5{pre}": float((rank <= 5).mean()),
                        f"n_test{pre}": len(y)})
            with open(g / f"{stem}{rc.suffix(t)}__pred.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f)
                if t == "hfad":
                    wr.writerow(["word_id", "label", "npz", "correct_top1", "top5_pred_word_ids"])
                    for r in rows[t]:
                        wr.writerow([r["word_id"], r["english_label"], Path(r["npz_path"]).name, 0, ""])
                else:
                    wr.writerow(["word_id", "label", "npz", "start_frame", "end_frame", "correct_top1",
                                 "top5_pred_word_ids"])
                    for r in rows[t]:
                        wr.writerow([r["word_id"], r["english_label"], Path(r["npz_path"]).name,
                                     r.get("start_frame") or "", r.get("end_frame") or "", 0, ""])
        (g / f"{stem}.json").write_text(json.dumps(rec), encoding="utf-8")
    return g


def fake_ref(g: Path, ref: Path, d: dict, st) -> Path:
    ref.mkdir(parents=True, exist_ok=True)
    for s in rc.SEEDS:
        stem = rc.stem("ctrl", s)
        for x in (".json", *[f"{rc.suffix(t)}__{k}" for t in st.REF_TESTS[d["mode"]] for k in ("pred.csv", "logits.npy")]):
            shutil.copy2(g / f"{stem}{x}", ref / f"{stem}{x}")
    return ref


def score(env, grid, out, ref=None, **kw):
    return env.st.run(grid, out, env.d["mode"], None, ref or env.ref, check_freeze=False, roles=env.w.roles,
                      intake=env.w.intake, lm_root=env.lm, kaggle_manifest=env.tmp / "none.json", presence={}, **kw)


def make_env(tmp: Path, mp, n_test: int, n_train: int, mode: str = "look", eff=None, n_boot: int = 2000):
    import rep12_make_sets as ms
    import rep12_stats as st
    mp.setattr(rc, "N_BOOT", n_boot)
    w = world(tmp / "root", mp, n_test, n_train)
    d = design(w, mode)
    ms.write(d)
    lm = fake_landmarks(tmp / "lm", d)
    grid = fake_grid(tmp / "grid", d, st, lm, eff)
    return SimpleNamespace(st=st, ms=ms, w=w, d=d, lm=lm, tmp=tmp, grid=grid, ref=fake_ref(grid, tmp / "ref", d, st))


def planted(d: dict, r2: float = 0.0, r3: float = 0.0, r4: float = 0.0) -> dict:
    """Effects on the true-class logit: rep - dup = r2 on Hassan / PakSign; rep - one = r3 and rep - dup = r4 on
    every held-out replication set."""
    eff = {}
    for t in d["test_sets"]:
        if t in rc.R2_SETS:
            eff[("rep", t)] = r2
        elif t != "hfad":
            eff[("rep", t)] = max(r3, r4)
            eff[("one", t)] = max(r3, r4) - r3
            eff[("dup", t)] = max(r3, r4) - r4
    return eff


@pytest.fixture(scope="module")
def helped(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("helped")
    w = world(tmp / "probe", mp, 3, 3)
    eff = planted(design(w), r2=1.5, r3=1.0, r4=1.0)
    env = make_env(tmp, mp, 3, 3, eff=eff)
    env.res = score(env, env.grid, tmp / "out")
    yield env
    mp.undo()


def test_scorer_recovers_planted_effects(helped):
    res, d = helped.res, helped.d
    assert res["reproduction"] == "exact" and res["K"] == 3 and res["m"] == 4
    assert res["r2"] == "HELPED" and res["r3"] == "HELPED" and res["r4"] == "HELPED" and res["role"] == "joins"
    assert all(x["d"] > 0.05 for x in res["r3_per_person"].values())
    c = res["r2_contrast"]
    assert c["tests"] == ["hassan", "paksign"] and c["floor"] == rc.FLOOR_R2
    assert c["se"] ** 2 >= c["se_boot"] ** 2 + rc.FLOOR_R2 / 6 - 1e-12           # the floor enters the SE
    c3 = res["r3_contrast"]
    assert c3["floor"] == rc.FLOOR_REP and c3["se"] ** 2 >= c3["se_boot"] ** 2 + rc.FLOOR_REP / 6 - 1e-12
    assert abs(c3["se"] - np.sqrt(c3["se_boot"] ** 2 + max(c3["seed_var"], rc.FLOOR_REP) / 6)) < 1e-12
    fam = res["r1"]["families"]
    assert len(fam["headline: without person205"]["people"]) == 3
    assert len(fam["with person205 (his level seen before)"]["people"]) == 4
    assert all(p["kind"].startswith("counted") for p in res["r1"]["people"].values())
    rep = (helped.tmp / "out" / "REP12.md").read_text(encoding="utf-8")
    assert "**R2: HELPED**" in rep and "**R3: HELPED**" in rep and "seen before" in rep


def test_scorer_null_is_unclear_and_hurt(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch, 3, 2)
    res = score(env, env.grid, tmp_path / "out")
    assert res["r2"] == "UNCLEAR" and res["r3"] == "UNCLEAR" and res["r4"] == "UNCLEAR" and res["role"] == "stays"
    g = fake_grid(tmp_path / "hurt", env.d, env.st, env.lm, planted(env.d, r2=-1.5, r3=-1.0, r4=-1.0))
    res = score(env, g, tmp_path / "out_hurt", ref=fake_ref(g, tmp_path / "ref_hurt", env.d, env.st))
    assert res["r2"] == "HURT" and res["r3"] == "HURT" and res["r4"] == "HURT" and res["role"] == "stays"


def test_scorer_no_r3_r4_verdict_below_three_people(tmp_path, monkeypatch):
    d0 = None
    w = world(tmp_path / "probe", monkeypatch, 1, 2)
    d0 = design(w)
    env = make_env(tmp_path, monkeypatch, 1, 2, eff=planted(d0, r3=1.5, r4=1.5))
    assert env.d["m"] == 2
    res = score(env, env.grid, tmp_path / "out")
    assert res["r3"] is None and res["r4"] is None                      # strong effect, but only 2 people
    assert res["r3_contrast"]["d"] > rc.Z * res["r3_contrast"]["se"]       # the numbers are shown, descriptive
    rep = (tmp_path / "out" / "REP12.md").read_text(encoding="utf-8")
    assert "**R3: no verdict**" in rep and "**R4: no verdict**" in rep


def test_decide_people_rules():
    import rep12_stats as st
    c = {"d": 0.1, "se": 0.02}
    good = {f"p{i}": {"d": 0.1, "se": 0.03} for i in range(4)}
    assert st.decide_people(c, good, 4) == "HELPED"
    assert st.decide_people(c, good, 2) is None
    half = dict(good, p0={"d": -0.01, "se": 0.03}, p1={"d": -0.01, "se": 0.03})   # 2 of 4 > 0: not more than half
    assert st.decide_people(c, half, 4) == "UNCLEAR"
    one_bad = dict(good, p3={"d": -0.2, "se": 0.03})                               # one person clearly hurt
    assert st.decide_people(c, one_bad, 4) == "UNCLEAR"
    assert st.decide_people({"d": -0.1, "se": 0.02}, {k: {"d": -0.1, "se": 0.03} for k in good}, 4) == "HURT"
    assert st.decide_r2({"d": 0.1, "se": 0.02, "t": {"a": {"d": 0.1, "se": 0.05}, "b": {"d": -0.001, "se": 0.05}}}) \
        == "UNCLEAR"                                                               # both sets must be > 0


def test_crossed_bootstrap_shares_word_draws(helped):
    """One Index: the same word counts for every test set; replication people and PakSign people resampled."""
    st = helped.st
    I = st.Index({"a": {}}, [r["word_id"] for r in rc.pairs()], helped.d)
    assert I.cw.shape == (rc.N_BOOT, 100) and I.cp.shape[1] == 5 and I.cq.shape[1] == helped.d["m"]
    assert np.allclose(I.cw.sum(1), 100) and np.allclose(I.cq.sum(1), helped.d["m"])
    v = {g: np.arange(100, dtype=float) + k for k, g in enumerate(I.fam)}
    pt = I.agg_people(v, I.fam)
    assert abs(pt[0] - (49.5 + np.mean(range(len(I.fam))))) < 1e-9
    assert np.isfinite(I.agg_people(v, I.fam, boot=True)).all()


# ------------------------------------------------------------------------------------------------ gates: no metric

def _no_metric(text: str) -> None:
    for word in ("RR", "top-1 0.", "top1 0.", "top5 0.", "R1", "R2", "R3", "HELPED", "UNCLEAR"):
        assert word not in text, word


def test_gate_tampered_metric_prints_no_metric(helped, tmp_path, capsys):
    g = tmp_path / "g"
    shutil.copytree(helped.grid, g)
    st = rc.stem("ctrl", 3)
    rec = json.loads((g / f"{st}.json").read_text(encoding="utf-8"))
    rec["top1_hassan"] = 0.987654
    (g / f"{st}.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(helped.st.Gate) as e:
        score(helped, g, tmp_path / "out")
    msg = str(e.value) + capsys.readouterr().out
    assert "0.987654" not in msg and "do not fit" in msg
    _no_metric(msg)
    assert not (tmp_path / "out" / "REP12.md").exists()


def test_gate_repeated_rows_counted(helped, tmp_path, capsys):
    """A run that trained on the list's 100K rows minus the repeats (the loader dropped them) is refused."""
    g = tmp_path / "g"
    shutil.copytree(helped.grid, g)
    K = helped.d["K"]
    st = rc.stem(f"one_{K}_r1", 0)
    rec = json.loads((g / f"{st}.json").read_text(encoding="utf-8"))
    names = rec["train_clips"]
    rec["train_clips"] = names[:191] + names[191:291]                      # only one copy of the 100 clips
    rec["n_train"] = len(rec["train_clips"])
    (g / f"{st}.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(helped.st.Gate, match="other than its frozen lists"):
        score(helped, g, tmp_path / "out")
    _no_metric(capsys.readouterr().out)


@pytest.mark.parametrize("break_", ["missing_file", "copied_run", "list_changed", "reproduction"])
def test_gates_stop_without_metric(helped, tmp_path, capsys, break_):
    g = tmp_path / "g"
    shutil.copytree(helped.grid, g)
    ref = helped.ref
    K = helped.d["K"]
    if break_ == "missing_file":
        (g / f"{rc.stem('ctrl', 2)}__paksign__logits.npy").unlink()
    elif break_ == "copied_run":
        for x in ("__hassan__logits.npy", "__hassan__pred.csv"):
            shutil.copy2(g / f"{rc.stem(f'rep_{K}', 0)}{x}", g / f"{rc.stem(f'rep_{K}', 1)}{x}")
        a = json.loads((g / f"{rc.stem(f'rep_{K}', 0)}.json").read_text(encoding="utf-8"))
        b = json.loads((g / f"{rc.stem(f'rep_{K}', 1)}.json").read_text(encoding="utf-8"))
        b.update({k: a[k] for k in ("top1_hassan", "top5_hassan")})
        (g / f"{rc.stem(f'rep_{K}', 1)}.json").write_text(json.dumps(b), encoding="utf-8")
    elif break_ == "list_changed":
        p = rc.resolve(helped.d["arms"][f"dup_{K}"]["list"])
        old = p.read_bytes()
        p.write_bytes(old.replace(b",dictionary\n", b",dictionary \n", 1))
    else:
        ref = tmp_path / "ref"
        shutil.copytree(helped.ref, ref)
        lg = np.load(ref / f"{rc.stem('ctrl', 0)}__hassan__logits.npy")
        np.save(ref / f"{rc.stem('ctrl', 0)}__hassan__logits.npy", lg[::-1].copy())
        rows = list(csv.reader(open(ref / f"{rc.stem('ctrl', 0)}__hassan__pred.csv", encoding="utf-8")))
        with open(ref / f"{rc.stem('ctrl', 0)}__hassan__pred.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([rows[0]] + rows[1:][::-1])
    try:
        with pytest.raises(helped.st.Gate):
            score(helped, g, tmp_path / "out", ref=ref)
    finally:
        if break_ == "list_changed":
            p.write_bytes(old)
    out = capsys.readouterr().out
    _no_metric(out)
    rep = tmp_path / "out" / "REP12.md"
    if rep.exists():                                      # only the reproduction gate writes a (metric-free) report
        assert break_ == "reproduction"
        text = rep.read_text(encoding="utf-8")
        _no_metric(text.split("## Reproduction gate", 1)[1].replace("reproduction", ""))
        assert "STOPPED" in text and not (tmp_path / "out" / "rep12_results.json").exists()


def test_freeze_gate(helped, tmp_path):
    st, d = helped.st, helped.d
    plan = tmp_path / "plan.md"
    plan.write_text("# plan\n\ntext\n", encoding="utf-8")
    with pytest.raises(st.Gate, match="no '## Addendum 1'"):
        st.check_frozen(d, "## Addendum 1", plan=plan, core=lambda _d: [])
    f = tmp_path / "x.csv"
    f.write_text("a\r\nb\r\n", encoding="utf-8")
    h = rc.text_sha256(f)
    body = "# plan\n\ntext\n"
    ok = body + f"## Addendum 1 (freeze)\n\n- `x.csv` sha256 `{h}`\n- plan text frozen at commit `abc1234`\n"
    plan.write_text(ok, encoding="utf-8")
    git = lambda args: (0, body.encode())                                    # noqa: E731
    pak = tmp_path / "pak.md"
    pak.write_text(f"{rc.PAK_ADDENDUM} (24 Nov)\n\nfor HFAD_REP12_PLAN.md\n", encoding="utf-8")
    a = st.check_frozen(d, "## Addendum 1", plan=plan, pak_plan=pak, root=tmp_path, git=git, core=lambda _d: ["x.csv"])
    assert a["commit"] == "abc1234"
    with pytest.raises(st.Gate, match="core files"):
        st.check_frozen(d, "## Addendum 1", plan=plan, pak_plan=pak, root=tmp_path, git=git,
                        core=lambda _d: ["x.csv", "y.csv"])
    with pytest.raises(st.Gate, match="differs from commit"):
        st.check_frozen(d, "## Addendum 1", plan=plan, pak_plan=pak, root=tmp_path,
                        git=lambda args: (0, b"# plan\n\nother text\n"), core=lambda _d: ["x.csv"])
    with pytest.raises(st.Gate, match="PakSign"):
        st.check_frozen(d, "## Addendum 1", plan=plan, pak_plan=tmp_path / "none.md", root=tmp_path, git=git,
                        core=lambda _d: ["x.csv"])
    f.write_text("changed\n", encoding="utf-8")
    with pytest.raises(st.Gate, match="changed or missing"):
        st.check_frozen(d, "## Addendum 1", plan=plan, pak_plan=pak, root=tmp_path, git=git, core=lambda _d: ["x.csv"])
    assert st.section("## Addendum 10 x\nA\n## Addendum 1 y\nB\n", "## Addendum 1").strip() == "B"
    assert st.body("text\n## Addendum 2 z\n") == "text\n"


def test_core_files_cover_lists_tests_and_repair(helped):
    core = helped.st.core_files(helped.d)
    for a in helped.d["arms"].values():
        if a["list"]:
            assert a["list"] in core
    for t, ts in helped.d["test_sets"].items():
        assert ts["csv"] in core
    assert "scripts/rep12_fix_glitches.py" in core and "configs/rep12_intake.csv" in core
    assert any(p.endswith("glitch_manifest.csv") for p in core)
    assert "configs/rep12_sets.json" in core or any(p.endswith("rep12_sets.json") for p in core)


def test_stage1_scores_r1_only(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch, 2, 1, mode="stage1")
    res = score(env, env.grid, tmp_path / "out")
    assert res["mode"] == "stage1" and "r2" not in res and "r3" not in res
    assert len(res["r1"]["families"]["headline: without person205"]["people"]) == 2
    assert "paksign" not in json.dumps(res["levels"])


# ------------------------------------------------------------------------------------------------ Kaggle wrapper

SAMPLE = [
    ("[result] rep_3 shots=2 seed=4: all top1/top5 0.412/0.650 (n=100) clean: 0.500/0.700 (n=60) full: 0.42/0.66 "
     "(n=90) | train-set loss (eval mode, no aug) 4.123->0.456 (after BN recal 0.457); epoch loss 3.900->0.400, step "
     "loss 4.000->0.300 (812.4s)",
     "[result] rep_3 shots=2 seed=4: metrics sealed | train-set loss (eval mode, no aug) 4.123->0.456 (after BN recal "
     "0.457); epoch loss 3.900->0.400, step loss 4.000->0.300 (812.4s)"),
    ("[w2] [result-extra] one_3_r1 shots=2 seed=0 rep12_person300: top1/top5 0.330/0.610 (n=100)",
     "[w2] [result-extra] one_3_r1 shots=2 seed=0 rep12_person300: metrics sealed (n=100)"),
    ("[result-extra] ctrl shots=2 seed=1 hassan: top1/top5 0.341/0.585 (n=41) clean: 0.400/0.650 (n=20)",
     "[result-extra] ctrl shots=2 seed=1 hassan: metrics sealed (n=41)"),
    ("| condition | shots | seeds | top1_all (n=100) | top5_all (n=100) |", None),
    ("|---|---|---|---|---|", None),
    ("| ctrl | 2 | 6 | 0.368 | 0.545 |", None),
    ("[w0] [run] rep_3 shots=2 seed=0 n_train=491 n_test=100 classes=100 device=cuda load={'pretrained': True}",
     "[w0] [run] rep_3 shots=2 seed=0 n_train=491 n_test=100 classes=100 device=cuda load={'pretrained': True}"),
    ("  epoch 50/200 loss 1.2345", "epoch 50/200 loss 1.2345"),
    ("[progress] [3/24 runs done, elapsed 0:41, ETA 4:30]", "[progress] [3/24 runs done, elapsed 0:41, ETA 4:30]"),
    ("[extra-test] rep12_person300: 100 clips from rep12_test_person300_front.csv",
     "[extra-test] rep12_person300: 100 clips from rep12_test_person300_front.csv"),
    ("[extra-train] rep12_one_3_r1 (pairs_csv): 300 clips, 100 words",
     "[extra-train] rep12_one_3_r1 (pairs_csv): 300 clips, 100 words"),
    ("[result] rep_3 shots=2 seed=4: all top1/top5 0.412/0.650 (n=100) | something else 0.9", None),   # unknown tail
    ("hfad top1 0.78", None), ("accuracy 0.5", None), ("RR 0.4444", None), ("some unknown line 0.412", None),
    ("ValueError: extra_train rep12_rep_3: 2 npz missing", "ValueError: extra_train rep12_rep_3: 2 npz missing"),
]


@pytest.mark.parametrize("line,want", SAMPLE)
def test_console_filter(line, want):
    import rep12_kaggle_run as kr
    assert kr.console_line(line) == want


def test_console_never_shows_a_metric_value():
    import rep12_kaggle_run as kr
    for line, _ in SAMPLE:
        shown = kr.console_line(line) or ""
        for v in ("0.412", "0.650", "0.330", "0.610", "0.341", "0.585", "0.368", "0.545", "0.500", "0.78", "0.4444"):
            assert v not in shown, (line, shown)


def test_console_writes_everything_to_the_sealed_log(tmp_path):
    import rep12_kaggle_run as kr
    shown = []
    con = kr.Console(tmp_path / "sealed.log", out=lambda s, flush=True: shown.append(s))
    for line, _ in SAMPLE:
        con.feed(line + "\n")
    con.close()
    assert (tmp_path / "sealed.log").read_text(encoding="utf-8").count("\n") == len(SAMPLE)
    assert con.hidden == sum(w is None for _, w in SAMPLE) and len(shown) == len(SAMPLE) - con.hidden


def test_job_groups_and_workers(tmp_path, monkeypatch):
    import rep12_kaggle_run as kr
    w = world(tmp_path / "root", monkeypatch, 2, 4)
    d = design(w)
    groups = kr.job_groups(d)
    assert sorted((c, s) for cs, ss in groups for c in cs for s in ss) == sorted(rc.run_stems(d))
    assert groups[-1] == (["ctrl", "dup_4", "rep_4"], list(rc.SEEDS))
    out = tmp_path / "grid"
    out.mkdir()
    (out / f"{rc.stem('ctrl', 0)}.claim").write_text("1\n")           # stale claim of a stopped session
    calls = []

    def runner(cmd, con):                                                # fake train_grid: claim and finish
        calls.append(cmd)
        conds = cmd[cmd.index("--conditions") + 1:cmd.index("--seeds")]
        seeds = cmd[cmd.index("--seeds") + 1:cmd.index("--claim")]
        assert "--claim" in cmd and "--no-collect" in cmd and "--workers" not in cmd
        for c in conds:
            for s in seeds:
                st = rc.stem(c, int(s))
                try:
                    f = open(out / f"{st}.claim", "x")
                except FileExistsError:
                    continue
                f.close()
                (out / f"{st}.json").write_text("{}")
        return 0

    con = kr.Console(tmp_path / "sealed.log", out=lambda s, flush=True: None)
    missing = kr.run_grid(d, ["python", "train_grid.py", "cfg"], out, con, workers=3, every_s=1000, runner=runner)
    con.close()
    assert missing == 0 and len(list(out.glob("*.json"))) == len(rc.run_stems(d))
    assert all(cmd[:3] == ["python", "train_grid.py", "cfg"] for cmd in calls)


def test_verify_all_refuses_smaller_test_set_and_wrong_hash(tmp_path, monkeypatch):
    import rep12_kaggle_run as kr
    w = world(tmp_path / "root", monkeypatch, 1, 2)
    d = design(w)
    import rep12_make_sets as ms
    ms.write(d)
    lm = tmp_path / "lm"
    rows = []
    for p in sorted(kr.needed_files(d)):
        f = lm / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(p.encode())
        rows.append({"flat": "", "rel_path": p, "sha256": rc.file_sha256(f), "role": "verify"})
    counts = kr.verify_all(d, rows, lm)
    assert counts == {t: ts["n"] for t, ts in d["test_sets"].items()}
    (lm / rows[0]["rel_path"]).write_bytes(b"changed")
    with pytest.raises(SystemExit, match="SHA-256"):
        kr.verify_all(d, rows, lm)
    with pytest.raises(SystemExit, match="not in"):
        kr.verify_all(d, rows[1:], lm)


def test_place_never_overwrites(tmp_path):
    import rep12_kaggle_run as kr
    src = tmp_path / "src"
    src.mkdir()
    (src / "a__b.npz").write_bytes(b"1")
    rows = [{"flat": "a__b.npz", "rel_path": "a/b.npz", "role": "data"}]
    assert kr.place(src, rows, tmp_path / "lm") == 1
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        kr.place(src, rows, tmp_path / "lm")
    with pytest.raises(SystemExit, match="not in the manifest"):
        kr.place(src, rows, tmp_path / "lm2", only={"a/b.npz", "c/d.npz"})


def test_kernel_meta_and_data_rows(tmp_path, monkeypatch):
    import rep12_kaggle_kernels as kk
    import rep12_make_sets as ms
    w = world(tmp_path / "root", monkeypatch, 1, 2)
    for mode in ("look", "stage1"):
        d = design(w, mode)
        ms.write(d)
        meta = kk.kernel_meta(d, "u", kk.CODE_SLUG, kk.DATA_SLUG, ["dataset:u/ck"])
        assert ("u/rumooz-paksign-data" in meta["dataset_sources"]) == (mode == "look")
        assert meta["is_private"] and meta["id"] == f"u/{kk.SLUG[mode]}"
        steps = kk.ft_steps(d, 4)
        assert steps[0]["script"] == "scripts/rep12_kaggle_run.py"
        assert all(p.startswith(rc.FIXED_DIR + "/") for p in kk.data_rows(d))
    d = design(w)
    assert len(kk.data_rows(d)) == 100 * d["K"] + 100 * (len(d["test_sets"]) - 4)


def test_mode_of_config():
    import rep12_kaggle_run as kr
    assert kr.mode_of("configs/experiments/rep12/rep12_grid.yaml") == "look"
    assert kr.mode_of("configs/experiments/rep12/rep12_stage1.yaml") == "stage1"
