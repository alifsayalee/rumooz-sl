"""Attack the scorer's guards on mutated copies of valid fake grids. In-process (one python), check_freeze=False except
for the freeze attacks. Writes out/attacks.json and prints a table: attack | expected | observed.

    python -I attack.py
"""
from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("rep_stats", ROOT / "scripts/rep_stats.py")
rs = importlib.util.module_from_spec(spec)
sys.modules["rep_stats"] = rs
spec.loader.exec_module(rs)
rc = rs.rc

PRES = {t: {"clips": rc.EXPECTED_N[t], "frames": {"all": 1, "rest": 1, "raised": 0},
            **{f"{s}_{k}": 0.5 for s in ("left", "right") for k in ("all", "rest", "raised")}} for t in rc.TESTS}
WORK = HERE / "attack_work"
BASE = HERE / "grids" / "syn_helped"
BASE_REF = HERE / "grids" / "syn_helped_ref"
REAL = HERE / "grids" / "real0"
results = []


def fresh(src: Path, name: str) -> Path:
    d = WORK / name
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(src, d)
    return d


def score(grid, ref=BASE_REF, **kw):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            res = rs.run(Path(grid), WORK / "out", ref_grid=Path(ref), check_freeze=kw.pop("check_freeze", False),
                         presence=PRES, **kw)
        return "ACCEPTED", res
    except SystemExit as e:
        return "REFUSED: " + str(e)[:150], None
    except Exception as e:  # noqa: BLE001
        return f"CRASH {type(e).__name__}: {str(e)[:120]}", None


def record(attack, expected, obs, note=""):
    results.append({"attack": attack, "expected": expected, "observed": obs, "note": note})
    print(f"- {attack} | expected: {expected} | observed: {obs} {note}")


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jsave(p, d):
    Path(p).write_text(json.dumps(d, indent=1), encoding="utf-8")


def key_numbers(res):
    return (res["stage1"]["q1"], res["q3"], res["q5"], res["role"], round(res["q3_contrast"]["d"], 12),
            round(res["q3_contrast"]["se"], 12), round(res["stage1"]["q1_contrast"]["d"], 12),
            round(res["stage1"]["levels"]["p205"]["rr"], 12), round(res["stage1"]["levels"]["p205_cut"]["rr"], 12))


def main():
    WORK.mkdir(exist_ok=True)
    st0, base_res = score(BASE)
    record("baseline syn_helped", "accepted, exact", f"{st0}, {base_res['reproduction']}")
    base_key = key_numbers(base_res)

    # ---------------- freeze check
    st, _ = score(BASE, check_freeze=True)
    record("freeze: real repo state (no Addendum 1 yet)", "refused", st)
    tmp_plan = WORK / "plan_tmp.md"
    body = (ROOT / "docs/ml/HFAD_REP_PLAN.md").read_text(encoding="utf-8")
    files = rc.freeze_files()
    have = [p for p in files if (ROOT / p).is_file()]
    missing_now = [p for p in files if not (ROOT / p).is_file()]
    lines = [f"- `{p}` sha256 `{rc.text_sha256(ROOT / p)}`" for p in have]
    for nm, ls in [("one file unlisted", lines[1:]), ("one wrong hash", [lines[0][:-66] + "`" + "0" * 64 + "`"] + lines[1:]),
                   ("all listed, commit HEAD (plan not committed)", lines)]:
        txt = body + "\n## Addendum 1: freeze\n\n" + "\n".join(ls) + "\n- plan text frozen at commit `322975b`\n"
        tmp_plan.write_text(txt, encoding="utf-8")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                rc.check_frozen(plan=tmp_plan)
            obs = "PASSED"
        except SystemExit as e:
            obs = "REFUSED: " + str(e)[:140]
        record(f"freeze: Addendum 1 with {nm}", "refused", obs,
               f"(files the freeze list names but absent now: {len(missing_now)} {missing_now[:2]})")

    # ---------------- reproduction gate (real0 vs the REAL Spreadthesign reference)
    st, r = score(REAL, ref=rc.ST_REF_GRID, lm_root=rc.LANDMARKS)
    record("repro: real0 (ctrl/dup/pair = ST bytes) vs real ST reference", "exact", f"{st}, {r and r['reproduction']}")
    g = fresh(REAL, "repro_approx")
    f = g / "dup__shots-2__seed-3__hassan__logits.npy"
    a = np.load(f)
    a[0, 0] += 1e-4
    np.save(f, a)
    st, r = score(g, ref=rc.ST_REF_GRID)
    record("repro: dup seed 3 one hassan logit +1e-4", "approximate (stats reported)",
           f"{st}, {r and r['reproduction']} {r and r['reproduction_stats']}")
    # approximate + data hash differs -> stop
    for p in g.glob("*.json"):
        d = jload(p)
        d["data_hash"] = "000000000000"
        jsave(p, d)
    st, r = score(g, ref=rc.ST_REF_GRID)
    record("repro: logits differ AND data hash differs from the reference (all runs)", "stop", st)
    # exact logits but data hash differs
    g = fresh(REAL, "repro_dh_exact")
    for p in g.glob("*.json"):
        d = jload(p)
        d["data_hash"] = "000000000000"
        jsave(p, d)
    st, r = score(g, ref=rc.ST_REF_GRID)
    record("repro: logits bit-identical but data hash differs (all runs)", "exact (+note) or stop: plan silent",
           f"{st}, {r and r['reproduction']}")
    # a setting differs from the reference (consistently in all 42 runs, so the mixed-settings check passes)
    g = fresh(REAL, "repro_setting")
    for p in g.glob("*.json"):
        d = jload(p)
        d["train_cfg"]["lr"] = 0.0011
        jsave(p, d)
    st, r = score(g, ref=rc.ST_REF_GRID)
    record("repro: train_cfg.lr differs from the reference (all runs)", "stop", st)
    # loader setting differs only (exact logits)
    g = fresh(REAL, "repro_loader")
    for p in g.glob("*.json"):
        d = jload(p)
        d["loader_cfg"]["target_fps"] = 30.0
        jsave(p, d)
    st, r = score(g, ref=rc.ST_REF_GRID)
    record("repro: loader_cfg differs from reference, logits identical", "stop", st)
    # env differs only (torch version) with identical logits / with differing logits
    g = fresh(REAL, "repro_env")
    for p in g.glob("*.json"):
        d = jload(p)
        d["env"]["torch"] = "2.99.0"
        jsave(p, d)
    st, r = score(g, ref=rc.ST_REF_GRID)
    record("repro: env.torch differs from the reference (all runs), logits identical", "exact (env not a 'setting')",
           f"{st}, {r and r['reproduction']}")
    # missing reference file
    ref2 = WORK / "ref_missing"
    if ref2.exists():
        shutil.rmtree(ref2)
    ref2.mkdir()
    for p in rc.ST_REF_GRID.glob("*__shots-*"):
        if p.name.startswith(("ctrl", "dup", "pair")) and not p.name.endswith("model.pt"):
            shutil.copy2(p, ref2 / p.name)
    (ref2 / "pair__shots-0__seed-4__paksign__logits.npy").unlink()
    st, r = score(REAL, ref=ref2)
    record("repro: one reference file missing", "stop (clean)", st)
    # reference train_clips differ (a different 2-shot draw)
    ref3 = WORK / "ref_clips"
    if ref3.exists():
        shutil.rmtree(ref3)
    shutil.copytree(ref2, ref3)
    shutil.copy2(rc.ST_REF_GRID / "pair__shots-0__seed-4__paksign__logits.npy", ref3)
    d = jload(ref3 / "ctrl__shots-2__seed-1.json")
    d["train_clips"] = d["train_clips"][::-1]
    jsave(ref3 / "ctrl__shots-2__seed-1.json", d)
    st, r = score(REAL, ref=ref3)
    record("repro: reference ctrl seed 1 train_clips in another order", "stop (or exact: plan silent)", st)
    # code commit check (only used on the approximate path)
    pr = rc.code_commit_problems("e14fc3e", {"scripts/rep_stats.py": rc.text_sha256(ROOT / "scripts/rep_stats.py")})
    record("repro: code_commit_problems(e14fc3e, rep_stats.py frozen)", "problem (file absent there)", pr)
    pr = rc.code_commit_problems("e14fc3e-dirty", {})
    record("repro: code_commit_problems('<c>-dirty')", "problem", pr)
    pr = rc.code_commit_problems("e14fc3e", {"scripts/st_stats.py": rc.text_sha256(ROOT / "scripts/st_stats.py")})
    record("repro: code_commit_problems(e14fc3e, st_stats.py as at that commit)", "no problem", pr)

    # ---------------- leak guard by (test set, path) on the frozen lists
    try:
        rs.check_lists()
        record("leak: the real frozen lists", "pass", "PASS")
    except SystemExit as e:
        record("leak: the real frozen lists", "pass", "REFUSED " + str(e))
    orig = rc.list_paths
    for nm, arm, inj in [("dup_t list holds a tasks/hfad test clip", "dup_t", "tasks/hfad/pk-hfad-1_airplane.npz"),
                         ("dup list holds a hfad_rep clip (p205 scored on dup)", "dup", "hfad_rep/person205_front/pk-hfad-1_airplane.npz"),
                         ("rep list holds a hassan test clip", "rep", "hassan/u5rmVpqgzDs_11.npz"),
                         ("pair list holds a legacy hfad clip", "pair", "hfad/pk-hfad-1_airplane.npz"),
                         ("rep_t list holds a tasks/hassan clip", "rep_t", "tasks/hassan/u5rmVpqgzDs_11.npz"),
                         ("ctrl ... (shots-2 draw) cannot be injected; dup gets a paksign clip", "dup", "paksign/P1_S9_V1.npz")]:
        rc.list_paths = (lambda a, _arm=arm, _inj=inj: orig(a) + [_inj] if a == _arm else orig(a))
        rs.rc.list_paths = rc.list_paths
        try:
            rs.check_lists()
            obs = "PASS (not caught)"
        except SystemExit as e:
            obs = "REFUSED: " + str(e)[:110]
        record(f"leak: {nm}", "refused", obs)
    rc.list_paths = orig
    rs.rc.list_paths = orig

    # run tied to its list by names: a run whose train_clips swap one dictionary clip for an HFAD test clip name
    g = fresh(BASE, "leak_names")
    d = jload(g / "dup__shots-2__seed-2.json")
    d["train_clips"][0] = "pk-hfad-1_airplane.npz#1"
    jsave(g / "dup__shots-2__seed-2.json", d)
    st, _ = score(g)
    record("leak: dup seed 2 train_clips has an HFAD clip name", "refused", st)
    # pair_t run claims st_pair's hash (legacy points) with the right name
    g = fresh(BASE, "wrong_hash")
    d = jload(g / "pair_t__shots-0__seed-0.json")
    d["extra_train_hash"] = jload(BASE / "pair__shots-0__seed-0.json")["extra_train_hash"]
    jsave(g / "pair_t__shots-0__seed-0.json", d)
    st, _ = score(g)
    record("list: pair_t seed 0 carries pair's list hash (same clip names)", "refused", st)
    # run from the wrong list: dup_t seed 2 JSON is really a rep_t run renamed
    g = fresh(BASE, "wrong_list")
    d = jload(g / "rep_t__shots-0__seed-2.json")
    d.update(condition="dup_t")
    jsave(g / "dup_t__shots-0__seed-2.json", d)
    st, _ = score(g)
    record("list: dup_t seed 2 is a rep_t run relabelled dup_t", "refused", st)
    g = fresh(BASE, "wrong_list2")
    shutil.copy2(g / "rep_t__shots-0__seed-2.json", g / "dup_t__shots-0__seed-2.json")
    st, _ = score(g)
    record("list: dup_t seed 2 JSON is rep_t's file", "refused", st)

    # ---------------- exact test-set membership / silently smaller
    def edit_pred(grid, stem, t, fn):
        p = grid / f"{stem}{rc.SUFFIX[t]}__pred.csv"
        lp = grid / f"{stem}{rc.SUFFIX[t]}__logits.npy"
        with open(p, encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        lg = np.load(lp)
        rows2, lg2 = fn(rows, lg)
        with open(p, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(rows2)
        np.save(lp, lg2)

    g = fresh(BASE, "short")
    edit_pred(g, "rep__shots-2__seed-4", "hassan", lambda r, l: (r[:-1], l[:-1]))
    st, _ = score(g)
    record("membership: rep seed 4 hassan has 40 of 41 clips", "refused", st)
    g = fresh(BASE, "dupclip")
    edit_pred(g, "pair_t__shots-0__seed-1", "p205", lambda r, l: (r[:-1] + [r[1]], np.vstack([l[:-1], l[:1]])))
    st, _ = score(g)
    record("membership: pair_t seed 1 p205 repeats one clip in place of another", "refused", st)
    g = fresh(BASE, "otherclip")

    def other(r, l):
        r = [x[:] for x in r]
        r[5][2] = "pk-hfad-1_notatest.npz"
        return r, l
    edit_pred(g, "ctrl__shots-2__seed-0", "hfad_t", other)
    st, _ = score(g)
    record("membership: ctrl seed 0 hfad_t has a clip outside the list", "refused", st)
    g = fresh(BASE, "n_clips")
    for p in g.glob("*.json"):
        d = jload(p)
        d["extra_test_sets"]["p205_cut"]["n_clips"] = 99
        jsave(p, d)
    st, _ = score(g)
    record("membership: every run says it loaded 99 p205_cut clips", "refused", st)
    g = fresh(BASE, "rowperm")

    def perm(r, l):
        idx = np.random.default_rng(5).permutation(len(l))
        return [r[0]] + [r[1 + i] for i in idx], l[idx]
    edit_pred(g, "rep__shots-2__seed-3", "paksign", perm)
    edit_pred(g, "ctrl__shots-2__seed-5", "p205", perm)
    st, r = score(g)
    record("membership: rows permuted consistently (pred + logits) in two files", "accepted, same numbers",
           f"{st}, same numbers: {r is not None and key_numbers(r) == base_key}")
    # swap p205 and p205_cut files of ctrl seed 0 (same clip names; cut columns differ)
    g = fresh(BASE, "swap_cut")
    s0 = "ctrl__shots-2__seed-0"
    for k in ("__pred.csv", "__logits.npy"):
        a_, b_ = g / f"{s0}__p205{k}", g / f"{s0}__p205_cut{k}"
        tmp = g / "tmp.x"
        a_.rename(tmp); b_.rename(a_); tmp.rename(b_)
    st, r = score(g)
    record("membership: ctrl seed 0 p205 <-> p205_cut files swapped (start/end columns disagree with the list)",
           "refused", f"{st}; Q2 p205 rr {base_res['stage1']['levels']['p205']['rr']:.4f} -> "
                      f"{r and r['stage1']['levels']['p205']['rr']:.4f}")
    g = fresh(BASE, "swap_t")
    for s in range(6):
        st_ = f"dup__shots-2__seed-{s}"
        for k in ("__logits.npy",):
            a_, b_ = g / f"{st_}__hassan{k}", g / f"{st_}__hassan_t{k}"
            tmp = g / "tmp.x"
            a_.rename(tmp); b_.rename(a_); tmp.rename(b_)
        for k in ("__pred.csv",):
            a_, b_ = g / f"{st_}__hassan{k}", g / f"{st_}__hassan_t{k}"
            tmp = g / "tmp.x"
            a_.rename(tmp); b_.rename(a_); tmp.rename(b_)
    st, r = score(g)
    record("membership: dup (all seeds) hassan <-> hassan_t files swapped", "refused",
           f"{st}; Q3 d {base_res['q3_contrast']['d']:+.4f} -> {r and r['q3_contrast']['d']:+.4f}")
    g = fresh(BASE, "wrong_word")

    def ww(r, l):
        r = [x[:] for x in r]
        r[3][0] = r[4][0]
        return r, l
    edit_pred(g, "rep__shots-2__seed-0", "hassan", ww)
    st, r = score(g)
    record("membership: rep seed 0 hassan row 3 carries another word id (name unchanged)", "refused", st)

    # ---------------- rep / rep_t never scored on p205
    g = fresh(BASE, "rep_p205")
    for arm in ("rep", "rep_t"):
        for s in range(6):
            for t in ("p205", "p205_cut"):
                lp = g / f"{rc.stem(arm, s)}__{t}__logits.npy"
                a = np.load(lp)
                a[:] = 0
                a[np.arange(len(a)), 0] = 1e3
                np.save(lp, a)
    st, r = score(g)
    record("p205: rep / rep_t p205 + p205_cut logits replaced by garbage", "accepted, numbers unchanged",
           f"{st}, unchanged: {r is not None and key_numbers(r) == base_key and r['levels'] == base_res['levels']}; dropped {r and r['dropped']}")
    g = fresh(BASE, "rep_p205_gone")
    for arm in ("rep", "rep_t"):
        for s in range(6):
            for t in ("p205", "p205_cut"):
                for k in ("__logits.npy", "__pred.csv"):
                    (g / f"{rc.stem(arm, s)}__{t}{k}").unlink()
    st, r = score(g)
    record("p205: rep / rep_t p205 files absent", "accepted, unchanged",
           f"{st}, unchanged: {r is not None and key_numbers(r) == base_key}")

    # ---------------- non-finite logits
    for nm, val, stem_, t in [("NaN in rep_t seed 3 hassan_t", np.nan, "rep_t__shots-0__seed-3", "hassan_t"),
                              ("+inf in ctrl seed 0 p205_cut", np.inf, "ctrl__shots-2__seed-0", "p205_cut"),
                              ("-inf in dup seed 5 paksign", -np.inf, "dup__shots-2__seed-5", "paksign")]:
        g = fresh(BASE, "nonfinite")
        lp = g / f"{stem_}{rc.SUFFIX[t]}__logits.npy"
        a = np.load(lp)
        a[2, 7] = val
        np.save(lp, a)
        st, _ = score(g)
        record(f"non-finite: {nm}", "refused", st)

    # ---------------- mixed settings across runs
    for nm, fn in [("env.torch in rep seed 4", lambda d: d["env"].__setitem__("torch", "x")),
                   ("loader_cfg in pair_t seed 1", lambda d: d["loader_cfg"].__setitem__("target_fps", 30.0)),
                   ("git_commit in dup_t seed 0", lambda d: d.__setitem__("git_commit", "deadbee")),
                   ("select_kw in rep_t seed 5", lambda d: d["select_kw"].__setitem__("extra_variants", "none")),
                   ("spec.head_init in rep seed 0", lambda d: d["spec"].__setitem__("head_init", "random")),
                   ("spec.ckpt (another checkpoint) in all runs", None),
                   ("extra_test_sets hash of p205 in rep seed 1", lambda d: d["extra_test_sets"]["p205"].__setitem__("hash", "x")),
                   ("data_hash in pair seed 2", lambda d: d.__setitem__("data_hash", "x"))]:
        g = fresh(BASE, "mixed")
        if fn is None:
            for p in g.glob("*.json"):
                d = jload(p)
                d["spec"]["ckpt"] = "include_stgcn/x.ckpt"
                jsave(p, d)
        else:
            stem_ = {"rep seed 4": "rep__shots-2__seed-4", "pair_t seed 1": "pair_t__shots-0__seed-1",
                     "dup_t seed 0": "dup_t__shots-0__seed-0", "rep_t seed 5": "rep_t__shots-0__seed-5",
                     "rep seed 0": "rep__shots-2__seed-0", "rep seed 1": "rep__shots-2__seed-1",
                     "pair seed 2": "pair__shots-0__seed-2"}[nm.split(" in ")[1]]
            d = jload(g / f"{stem_}.json")
            fn(d)
            jsave(g / f"{stem_}.json", d)
        st, _ = score(g)
        record(f"mixed: {nm}", "refused", st)

    # ---------------- missing run / missing file
    g = fresh(BASE, "missing_run")
    for p in g.glob("rep_t__shots-0__seed-5*"):
        p.unlink()
    st, _ = score(g)
    record("missing: rep_t seed 5 (all files)", "refused", st)
    g = fresh(BASE, "missing_file")
    (g / "pair_t__shots-0__seed-2__hfad_t__logits.npy").unlink()
    st, _ = score(g)
    record("missing: one logits file (pair_t seed 2 hfad_t)", "refused", st)
    g = fresh(BASE, "seed6")
    for p in list(g.glob("rep__shots-2__seed-0*")):
        shutil.copy2(p, g / p.name.replace("seed-0", "seed-6"))
    st, _ = score(g)
    record("extra: a seed-6 rep run is present too", "refused or ignored", st)

    # ---------------- duplicated / swapped seeds
    g = fresh(BASE, "dup_seed")
    for t in rc.TESTS:
        for k in ("__logits.npy", "__pred.csv"):
            shutil.copy2(g / f"rep__shots-2__seed-0{rc.SUFFIX[t]}{k}", g / f"rep__shots-2__seed-1{rc.SUFFIX[t]}{k}")
    st, r = score(g)
    record("seeds: rep seed 1 outputs are byte copies of seed 0 (JSON says seed 1)", "refused",
           f"{st}; Q3 seed var {base_res['q3_contrast']['seed_var']:.6f} -> {r and r['q3_contrast']['seed_var']:.6f}")
    g = fresh(BASE, "dup_seed_all")
    for arm in ("pair_t", "pair"):
        for s in range(1, 6):
            for t in rc.TESTS:
                for k in ("__logits.npy", "__pred.csv"):
                    shutil.copy2(g / f"{rc.stem(arm, 0)}{rc.SUFFIX[t]}{k}", g / f"{rc.stem(arm, s)}{rc.SUFFIX[t]}{k}")
    st, r = score(g)
    record("seeds: pair and pair_t seeds 1-5 = copies of seed 0 (JSONs correct)", "refused",
           f"{st}; Q4 tasks SE {base_res['q4_tasks_group']['se']:.4f} -> {r and r['q4_tasks_group']['se']:.4f}")
    g = fresh(BASE, "swap_seed_json")
    a_, b_ = g / "dup__shots-2__seed-1.json", g / "dup__shots-2__seed-2.json"
    tmp = g / "tmp.json"
    a_.rename(tmp); b_.rename(a_); tmp.rename(b_)
    st, _ = score(g)
    record("seeds: dup seed 1 / seed 2 JSON files swapped", "refused", st)
    g = fresh(BASE, "swap_seed_all")
    for p in list(g.glob("dup__shots-2__seed-1*")) + list(g.glob("dup__shots-2__seed-2*")):
        p.rename(p.with_name(p.name.replace("seed-1", "seed-X").replace("seed-2", "seed-Y")))
    for p in list(g.glob("dup__shots-2__seed-X*")):
        p.rename(p.with_name(p.name.replace("seed-X", "seed-2")))
    for p in list(g.glob("dup__shots-2__seed-Y*")):
        p.rename(p.with_name(p.name.replace("seed-Y", "seed-1")))
    for s in (1, 2):
        d = jload(g / f"dup__shots-2__seed-{s}.json")
        d["seed"] = s
        jsave(g / f"dup__shots-2__seed-{s}.json", d)
    st, r = score(g)
    record("seeds: dup seeds 1 and 2 swapped consistently (files + JSON seed field)", "accepted; only the seed pairing moves",
           f"{st}; Q3 d same {r is not None and abs(r['q3_contrast']['d'] - base_res['q3_contrast']['d']) < 1e-12}, seed var "
           f"{base_res['q3_contrast']['seed_var']:.6f} -> {r and r['q3_contrast']['seed_var']:.6f}")

    # ---------------- class order
    g = fresh(BASE, "classperm")
    stem_ = "rep__shots-2__seed-2"
    d = jload(g / f"{stem_}.json")
    pi = np.random.default_rng(3).permutation(100)
    d["class_order"] = [d["class_order"][i] for i in pi]
    jsave(g / f"{stem_}.json", d)
    for t in rc.TESTS:
        lp = g / f"{stem_}{rc.SUFFIX[t]}__logits.npy"
        np.save(lp, np.load(lp)[:, pi])
    st, _ = score(g)
    record("class order: one run with permuted class order (logit columns permuted consistently)",
           "accepted (same numbers) or refused", st)

    (HERE / "out" / "attacks.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    finally:
        if WORK.exists():
            shutil.rmtree(WORK, ignore_errors=True)
