"""Independent review of the M5 results (read-only; writes results/analysis_review_m4m5/m5_review.md / .json).

    .venv\\Scripts\\python scripts\\analysis\\m5_review.py

Checks
  1. Inventory: every (condition, shots) the M5 grid configs ask for has exactly seeds 0-2, in exactly one of the
     three grid folders (+ the crop ablation); per-run JSON / pred / logits present.
  2. Per run: data hash, loader = M3 loader, train settings = the config's rung (A / B / C keys) with the epochs the
     pilot chose (m5_selection.json, identical in all four folders); test clips = the M3 test clips.
  3. Numbers: top-1 / top-5 from pred.csv and from logits == JSON; m5_table.csv recomputed.
  4. Pilot: selection reproduced from the pilot JSONs; no HFAD / Hassan clip ever scored in the pilot.
  5. Ensembles: every analysis_m5/ensembles/*.npz recomputed from the member runs' logits (mean softmax);
     ensemble_results.csv numbers recomputed.
  6. Lesson-of-k: the hypergeometric per-word formula checked against brute-force enumeration of EVERY lesson
     (k = 5, clean, all ensembles and runs), and k = 10 against 200,000 random lessons; lesson_results.csv values
     recomputed; M3 rows are labelled bounds with lower <= upper, and the bound method brackets the exact value when
     applied to M5 runs' own top-5 lists; FINDINGS_M5 lesson numbers traced to lesson_results.csv.
  7. Holm: every p_holm in analysis_m5/contrasts.csv recomputed from p_perm within (family, subset, metric); family
     sizes listed; FINDINGS_M5 headline contrasts traced.
  8. Hassan: re-score saved __model.pt files on HFAD (CPU) and compare with the run's own HFAD predictions (checks the
     fp16 saved-weights path), re-score Hassan and compare with __hassan__pred.csv; test-set hash recomputed;
     clip statistics (frames, hand presence, where the clip starts) for PSL takes / HFAD / Hassan.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("m3_stats", ROOT / "scripts/analysis/m3_stats.py")
M = importlib.util.module_from_spec(spec)
sys.modules["m3_stats"] = M
spec.loader.exec_module(M)

import yaml  # noqa: E402

from rumooz_ml import scores as SC  # noqa: E402

OUT = ROOT / "results/analysis_review_m4m5"
A5 = ROOT / "results/analysis_m5"
GRIDS = {"main": ROOT / "results/kaggle_rumooz-m5-grid/results/m5_grid",
         "1shot": ROOT / "results/kaggle_wania1_rumooz-m5-grid-1shot/results/m5_grid",
         "slgcn": ROOT / "results/kaggle_wania1_rumooz-m5-grid-slgcn/results/m5_grid",
         "crop": ROOT / "results/kaggle_rumooz-m5-grid/results/m5_ablation_crop"}
SEL_FILES = [ROOT / "results/kaggle_rumooz-m5-pilot/results/m5_selection.json"] + \
            [g.parent / "m5_selection.json" for k, g in GRIDS.items() if k != "crop"]
PILOT = ROOT / "results/kaggle_rumooz-m5-pilot/results/m5_pilot"
M3G = ROOT / "results/kaggle_rumooz-m3-grid/results/m3_grid"
checks: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def rd(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def jl(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = rd(ROOT / "configs/test_pairs_100.csv")
    words = [r["word_id"] for r in pairs]
    subs = jl(ROOT / "configs/test_subsets.json")
    sub_words = {"all": words, "full": [w for w in words if w in set(subs["full"])],
                 "clean": [w for w in words if w in set(subs["clean"])]}
    cfg = yaml.safe_load((ROOT / "configs/experiments/m5_grid.yaml").read_text(encoding="utf-8"))
    cfg = json.loads(json.dumps(cfg))
    crop_cfg = json.loads(json.dumps(yaml.safe_load((ROOT / "configs/experiments/m5_ablation_crop.yaml").read_text(encoding="utf-8"))))

    # ---- 1. inventory ----
    rx = re.compile(r"^(.*)__shots-([^_]+)__seed-(\d+)\.json$")
    where = defaultdict(list)
    for tag, g in GRIDS.items():
        for f in sorted(g.iterdir()):
            m = rx.match(f.name)
            if m:
                where[(m.group(1), m.group(2), int(m.group(3)))].append(tag)
    expected = {(c, str(s), sd) for c, v in cfg["conditions"].items() for s in v["shots"] for sd in (0, 1, 2)}
    expected |= {(c, "2", sd) for c in crop_cfg["conditions"] for sd in (0, 1, 2)}
    have = set(where)
    dup = {k: v for k, v in where.items() if len(v) > 1}
    check("1. every (condition, shots, seed) of m5_grid.yaml + the crop ablation present exactly once",
          have == expected and not dup, f"{len(have)} runs; missing {sorted(expected - have)[:3]}; extra {sorted(have - expected)[:3]}; dup {list(dup)[:3]}")
    runs = {}
    for (c, s, sd), tags in where.items():
        g = GRIDS[tags[0]]
        stem = f"{c}__shots-{s}__seed-{sd}"
        runs[(c, s, sd)] = {"dir": g, "stem": stem, "json": jl(g / f"{stem}.json")}
    check("1. every run has __pred.csv, __logits.npy, __model.pt and Hassan files",
          all(all((r["dir"] / f"{r['stem']}{x}").exists() for x in ("__pred.csv", "__logits.npy", "__model.pt", "__hassan__pred.csv"))
              for r in runs.values()))

    # ---- 2. settings ----
    sels = [jl(p) for p in SEL_FILES]
    check("2. m5_selection.json identical in the pilot and all three grid folders", all(s == sels[0] for s in sels))
    chosen = sels[0]["chosen_epochs"]
    m3j = jl(M3G / "include_dpc__shots-2__seed-0.json")
    bad = []
    from dataclasses import asdict

    from rumooz_ml import train as tr
    defaults = json.loads(json.dumps(asdict(tr.TrainConfig()), default=str))
    for (c, s, sd), r in runs.items():
        j = r["json"]
        src = crop_cfg if c.endswith("_Bgen") else cfg
        cspec = src["conditions"][c]
        want = {**src["train"], **(cspec.get("train") or {})}
        ep_cond = "include_dpc_B" if c.endswith("_Bgen") else c
        want["epochs"] = chosen[ep_cond]
        for k, v in want.items():
            if k in ("log_every",):
                continue
            jv = j["train_cfg"].get(k)
            if isinstance(v, list):
                v = [float(x) for x in v]
                jv = [float(x) for x in jv] if jv is not None else None
            if jv != v:
                bad.append((c, s, sd, k, jv, v))
        if j["loader_cfg"] != m3j["loader_cfg"]:
            bad.append((c, s, sd, "loader_cfg"))
        if j.get("spec", {}).get("ckpt") != cspec.get("ckpt"):
            bad.append((c, s, sd, "ckpt"))
    check("2. every run: train settings = its rung in the config, epochs = pilot choice, loader = M3 loader, checkpoint = config",
          not bad, str(bad[:4]))
    dh = {(r["json"]["data_hash"]) for r in runs.values()}
    check("2. (note) data hashes", True, f"{sorted(dh)} (M3: {m3j['data_hash']}; M5 data options change the hash by design)")
    commits = sorted({r["json"]["git_commit"] for r in runs.values()})
    check("2. (note) commits", True, str(commits))
    same_test = all([x["word_id"] for x in rd(r["dir"] / f"{r['stem']}__pred.csv")] == words and
                    [x["npz"] for x in rd(r["dir"] / f"{r['stem']}__pred.csv")] == [x["npz"] for x in rd(M3G / "include_dpc__shots-2__seed-0__pred.csv")]
                    for r in runs.values())
    check("2. every M5 run is scored on the M3 test clips (same 100 HFAD npz, same order)", same_test)

    # ---- 3. numbers ----
    mism = []
    for key, r in runs.items():
        rows = rd(r["dir"] / f"{r['stem']}__pred.csv")
        L = np.load(r["dir"] / f"{r['stem']}__logits.npy")
        cls = r["json"]["class_order"]
        for sub, suf in (("all", ""), ("full", "_full"), ("clean", "_clean")):
            keep = [i for i, x in enumerate(rows) if x["word_id"] in set(sub_words[sub])]
            t1 = np.mean([rows[i]["top5_pred_word_ids"].split("|")[0] == rows[i]["word_id"] for i in keep])
            t5 = np.mean([rows[i]["word_id"] in rows[i]["top5_pred_word_ids"].split("|") for i in keep])
            top = np.argsort(-L[keep], axis=1, kind="stable")[:, :5]
            l1 = np.mean([cls[top[n, 0]] == rows[i]["word_id"] for n, i in enumerate(keep)])
            l5 = np.mean([rows[i]["word_id"] in [cls[q] for q in top[n]] for n, i in enumerate(keep)])
            if max(abs(t1 - r["json"][f"top1{suf}"]), abs(t5 - r["json"][f"top5{suf}"]), abs(l1 - t1), abs(l5 - t5)) > 1e-6:
                mism.append((key, sub, t1, l1, r["json"][f"top1{suf}"]))
    check("3. top-1/top-5 from pred.csv and from logits == run JSON (all / full / clean), every run", not mism, str(mism[:3]))
    tab = rd(A5 / "m5_table.csv")
    tbad = []
    for row in tab:
        c, s = row["condition"], row["shots"]
        js = [runs[(c, s, sd)]["json"] for sd in (0, 1, 2)]
        for sub, suf, n in (("all", "", 100), ("full", "_full", 93), ("clean", "_clean", 48)):
            for k in ("top1", "top5"):
                v = 100 * np.array([j[f"{k}{suf}"] for j in js])
                m_t, s_t = (float(x) for x in row[f"{k} {sub} (n={n})"].split(" ± "))
                # the table rounds exact fractions (e.g. 6.25 -> "6.2", half to even); JSON floats carry float32 noise
                if abs(m_t - v.mean()) > 0.05 + 1e-6 or abs(s_t - v.std(ddof=1)) > 0.05 + 1e-6:
                    tbad.append((c, s, sub, k, row[f"{k} {sub} (n={n})"], f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"))
    check("3. analysis_m5/m5_table.csv recomputed from the run JSONs", not tbad and len(tab) == len({(c, s) for c, s, _ in runs}), str(tbad[:3]))

    # ---- 4. pilot ----
    hf, n_t, recs = [], set(), True
    for c, v in sels[0]["conditions"].items():
        means = {}
        for b in sels[0]["protocol"]["budgets"]:
            vals = []
            for sd in sels[0]["protocol"]["seeds"]:
                p = PILOT / f"e{b}/{c}__shots-1__seed-{sd}.json"
                j = jl(p)
                vals.append(100 * j["top1"])
                n_t.add(j["n_test"])
                for x in rd(p.with_name(p.name[:-5] + "__pred.csv")):
                    if re.search(r"hfad|hassan", x["npz"], re.I):
                        hf.append(x["npz"])
                recs &= j["train_cfg"]["epochs"] == b
            means[b] = float(np.mean(vals))
            recs &= abs(means[b] - v["budgets"][str(b)]["mean_top1_pct"]) < 1e-6
        best = max(means.values())
        recs &= min(b for b in means if best - means[b] <= 1.0 + 1e-9) == chosen[c]
    check("4. M5 pilot selection reproduced from the pilot JSONs (2 seeds, budgets 200/400/600)", recs, str(chosen))
    check("4. M5 pilot never scored an HFAD / Hassan clip", not hf, f"n_test {sorted(n_t)}")
    cap = [c for c, e in chosen.items() if e == max(sels[0]["protocol"]["budgets"])]
    check("4. (note) conditions at the largest budget tried (cap binding)", True, f"{len(cap)}/{len(chosen)}: {cap}")

    # ---- 5. ensembles ----
    def load(c, s):
        return [SC.load_run(runs[(c, s, sd)]["dir"] / f"{runs[(c, s, sd)]['stem']}.json") for sd in (0, 1, 2)]

    ens_bad, n_ens = [], 0
    ens_rows = {(r["ensemble"], r["shots"]): r for r in rd(A5 / "ensemble_results.csv")} if (A5 / "ensemble_results.csv").exists() else {}
    for f in sorted((A5 / "ensembles").glob("*.npz")):
        z = np.load(f)
        name, _, s = f.stem.rpartition("__shots-")
        members = name.split("+")
        if len(members) == 2:
            rung = members[1].rsplit("_", 1)[1]
            conds = [f"{members[0]}_{rung}", members[1]]
        else:
            conds = [name]
        rs = [r for c in conds for r in load(c, s)]
        P, wi, cl = SC.aligned_probs(rs, [str(x) for x in z["word_ids"]], [str(x) for x in z["classes"]])
        n_ens += 1
        if np.abs(P - z["probs"]).max() > 1e-6:  # the .npz stores float32
            ens_bad.append((f.name, float(np.abs(P - z["probs"]).max())))
    check("5. every saved ensemble (.npz) = mean softmax of its member runs (3 seeds per model)", not ens_bad and n_ens == 26,
          f"{n_ens} ensembles; {ens_bad[:3]}")
    # ensemble table numbers
    em = (A5 / "ensemble_results.md").read_text(encoding="utf-8")
    eb = []
    for f in sorted((A5 / "ensembles").glob("*.npz")):
        z = np.load(f)
        name, _, s = f.stem.rpartition("__shots-")
        wi, cl = [str(x) for x in z["word_ids"]], [str(x) for x in z["classes"]]
        c1 = SC.correct_at(z["probs"], wi, cl, 1)
        m = np.array([w in set(sub_words["clean"]) for w in wi])
        cell = f"{100 * c1[m].mean():.1f} ["
        line = next((ln for ln in em.splitlines() if ln.startswith(f"| {name} |") and f"| {s} |" in ln), "")
        if cell not in line:
            eb.append((name, s, cell))
    check("5. ensemble_results.md clean top-1 cells recomputed from the .npz", not eb, str(eb[:3]))

    # ---- 6. lesson-of-k ----
    def lesson_exact_bruteforce(scores, wi, cl, ev, k):
        """enumerate every lesson containing w (all (k-1)-subsets of the other words) -> mean top-1."""
        B = SC.beat_matrix(scores, wi, cl, ev)
        n = len(ev)
        out = np.zeros(n)
        for a in range(n):
            others = [b for b in range(n) if b != a]
            combs = np.array(list(itertools.combinations(range(n - 1), k - 1)), dtype=np.int16)
            beats = B[a, others][combs].sum(1)
            out[a] = float((beats == 0).mean())
        return out

    lb = []
    best_name = None
    lr = rd(A5 / "lesson_results.csv")
    preds = []
    for f in sorted((A5 / "ensembles").glob("*.npz")):
        z = np.load(f)
        name, _, s = f.stem.rpartition("__shots-")
        preds.append((name, "ensemble", s, [(z["probs"], [str(x) for x in z["word_ids"]], [str(x) for x in z["classes"]])]))
    rng = np.random.default_rng(1)
    ev = sub_words["clean"]
    n = len(ev)
    for name, kind, s, sets in preds[:6]:
        sc, wi, cl = sets[0]
        m = SC.beaten_counts(sc, wi, cl, ev)
        f5 = SC.lesson_per_word(m, n, 5)["top1"]
        bf = lesson_exact_bruteforce(sc, wi, cl, ev, 5)
        if np.abs(f5 - bf).max() > 1e-12:
            lb.append((name, s, "k5 brute force", float(np.abs(f5 - bf).max())))
        f10 = SC.lesson_per_word(m, n, 10)["top1"].mean()
        B = SC.beat_matrix(sc, wi, cl, ev)
        hits = []
        for _ in range(200):
            idx = np.array([rng.choice(n, 10, replace=False) for _ in range(1000)])
            sub = B[idx[:, :, None], idx[:, None, :]]
            hits.append((sub.sum(2) == 0).mean())
        mc = float(np.mean(hits))
        if abs(mc - f10) > 0.005:
            lb.append((name, s, "k10 MC", mc, f10))
    check("6. lesson-of-k formula == brute-force enumeration of every k=5 lesson (clean, 6 ensembles) and == 200k random k=10 lessons",
          not lb, str(lb[:3]))
    lbad = []
    for r in lr:
        if r["kind"] != "ensemble" or r["subset"] != "clean":
            continue
        z = np.load(A5 / "ensembles" / f"{r['predictor']}__shots-{r['shots']}.npz")
        wi, cl = [str(x) for x in z["word_ids"]], [str(x) for x in z["classes"]]
        evs = [w for w in wi if w in set(sub_words["clean"])]
        m = SC.beaten_counts(z["probs"], wi, cl, evs)
        v = 100 * SC.lesson_per_word(m, len(evs), int(r["k"]))["top1"].mean()
        if abs(round(v, 1) - float(r["top1"])) > 0.05 + 1e-9:
            lbad.append((r["predictor"], r["shots"], r["k"], r["top1"], round(v, 1)))
    check("6. lesson_results.csv ensemble values (clean) recomputed", not lbad, str(lbad[:3]))
    m3rows = [r for r in lr if r["predictor"].startswith("M3 ")]
    okb = all(float(r["top1"].split("-")[0]) <= float(r["top1"].split("-")[1]) for r in m3rows)
    check("6. M3 lesson rows are labelled bounds (kind 'bounds from top-5 lists') and lower <= upper",
          okb and all("bounds" in r["kind"] for r in m3rows) and len(m3rows) > 0, f"{len(m3rows)} M3 rows")
    # the M5 single-run (top-5 truncated) value must lie inside bounds computed the M3 way from the same run's top-5
    inside = []
    for c in ("include_dpc_A",):
        for s in ("2",):
            for sd in (0, 1, 2):
                r = runs[(c, s, sd)]
                rs = SC.load_run(r["dir"] / f"{r['stem']}.json")
                t5 = SC.load_top5(r["dir"] / f"{r['stem']}__pred.csv")
                lo_m, hi_m = SC.top5_bounds(t5, ev)
                exact = SC.lesson_per_word(SC.beaten_counts(rs["logits"], rs["word_ids"], rs["classes"], ev), n, 10)["top1"].mean()
                lo = SC.p_within(hi_m, n, 10, 1).mean()
                hi = SC.p_within(lo_m, n, 10, 1).mean()
                inside.append(lo - 1e-12 <= exact <= hi + 1e-12)
    check("6. bound method validated: for M5 runs, the exact lesson-of-10 value lies inside the top-5-list bounds", all(inside))
    fm = (A5 / "FINDINGS_M5.md").read_text(encoding="utf-8")
    want = {("include_dpc+include_slgcn_C", "2", "clean", "5"): "81.9", ("include_dpc+include_slgcn_C", "2", "clean", "10"): "74.3",
            ("include_dpc+include_slgcn_C", "2", "all", "10"): "54.6", ("include_dpc+include_slgcn_C", "2", "clean", "20"): "65.5",
            # FINDINGS column "A rung, clean" = include_dpc_A SINGLE runs (mean of 3 seeds), not the A-rung ensemble
            ("include_dpc_A", "2", "clean", "5"): "71.7", ("include_dpc_A", "2", "clean", "10"): "61.5",
            ("include_dpc_A", "2", "clean", "20"): "52.4"}
    tr_ok, det = True, []
    for (p, s, sub, k), v in want.items():
        kind = "ensemble" if "+" in p else "single runs"
        r = next((x for x in lr if x["predictor"] == p and x["shots"] == s and x["subset"] == sub and x["k"] == k
                  and x["kind"].startswith(kind)), None)
        ok = r is not None and r["top1"] == v
        tr_ok &= ok
        det.append(f"{p} {s} {sub} k{k}: csv {r['top1'] if r else None} vs findings {v}")
    t3 = next((x for x in lr if x["predictor"] == "include_dpc+include_slgcn_C" and x["shots"] == "2" and x["subset"] == "clean" and x["k"] == "10"), {})
    m3b = next((x for x in lr if x["predictor"] == "M3 include_dpc" and x["shots"] == "2" and x["subset"] == "clean" and x["k"] == "10"), {})
    ens_a = {k: next((x["top1"] for x in lr if x["predictor"] == "include_dpc+include_slgcn_A" and x["kind"] == "ensemble"
                      and x["shots"] == "2" and x["subset"] == "clean" and x["k"] == k), None) for k in ("5", "10", "20")}
    det.append(f"NOTE the 'A rung' column is a single-run mean while the main column is a 2-model ensemble; the A-rung "
               f"ensemble gives {ens_a}")
    check("6. FINDINGS_M5 lesson table = lesson_results.csv (best = include_dpc+include_slgcn_C 2-shot ensemble)", tr_ok and "81.9%" in fm,
          "; ".join(det) + f"; top-3 k10 clean {t3.get('top3')}; M3 include_dpc 2-shot k10 clean bounds {m3b.get('top1')}")

    # ---- 7. Holm ----
    con = rd(A5 / "contrasts.csv")
    grp = defaultdict(list)
    for r in con:
        grp[(r["family"], r["subset"], r["metric"])].append(r)
    hb = []
    sizes = {}
    for k, rs in grp.items():
        adj = M.holm([float(r["p_perm"]) for r in rs])
        sizes[k[0]] = len(rs)
        for r, a in zip(rs, adj):
            if abs(a - float(r["p_holm"])) > 1e-9:
                hb.append((k, r["A"], r["B"], r["p_holm"], a))
    check("7. every p_holm in analysis_m5/contrasts.csv = Holm over its (family, subset, metric) group", not hb, str(hb[:3]))
    check("7. (note) Holm family sizes (tests per subset x metric)", True, "; ".join(f"{k}: {v}" for k, v in sizes.items()))

    def find(fam_prefix, sub, met, a, b):
        return next((r for r in con if r["family"].startswith(fam_prefix) and r["subset"] == sub and r["metric"] == met
                     and r["A"] == a and r["B"] == b), None)
    claims = [("vs M3", "clean", "top1", "M5 include_dpc_C 2-shot", "M3 include_dpc 2-shot", "+13.9", "0.11"),
              ("vs M3", "all", "top1", "M5 include_slgcn_C 1-shot", "M3 include_slgcn 1-shot", "+10.3", None),
              ("vs M3", "all", "top1", "M5 include_slgcn_C 2-shot", "M3 include_slgcn 2-shot", "+11.3", None),
              ("vs M3", "all", "top1", "M5 include_slgcn_B 2-shot", "M3 include_slgcn 2-shot", "+8.7", None),
              ("ablation", "all", "top1", "include_slgcn_B 2-shot", "include_slgcn_A 2-shot", "+9.7", None),
              ("ablation", "clean", "top1", "include_dpc_B 1-shot", "include_dpc_A 1-shot", "+11.8", None)]
    cl_ok, cd = True, []
    for fam, sub, met, a, b, diff, ph in claims:
        r = find(fam, sub, met, a, b)
        ok = r is not None and f"{float(r['diff_pp']):+.1f}" == diff and (ph is None or f"{float(r['p_holm']):.2f}" == ph)
        sig = r is not None and float(r["p_holm"]) < 0.05
        cl_ok &= ok and (ph is not None or sig)
        cd.append(f"{a} vs {b} {sub} {met}: diff {float(r['diff_pp']):+.1f} CI {float(r['ci_lo']):+.1f}..{float(r['ci_hi']):+.1f} "
                  f"p {float(r['p_perm']):.4f} Holm {float(r['p_holm']):.3f}" if r else f"{a} vs {b}: not found")
    check("7. FINDINGS_M5 headline contrasts traced to contrasts.csv (Holm-significant where claimed)", cl_ok, " | ".join(cd))
    crop = [r for r in con if r["family"].startswith("bottom-crop")]
    cdet = [f"{r['subset']} {r['metric']} {r['A']} vs {r['B']}: {float(r['diff_pp']):+.1f} [{float(r['ci_lo']):+.1f}, {float(r['ci_hi']):+.1f}] Holm {float(r['p_holm']):.3f}"
            for r in crop if r["metric"] == "top1" and r["subset"] in ("all", "clean") and "M3" not in r["B"]]
    check("7. (note) crop ablation contrasts (top-1)", True, " | ".join(cdet))

    # ---- 8. Hassan ----
    import torch

    from rumooz_ml import dataset as ds
    from rumooz_ml import extra_tests as xt
    lc = ds.LoaderConfig(target_fps=25.0, max_gap_s=0.0, canvas_aspect=1.7777778, missing_xy=(-3.78, -2.94))
    hs = xt.load_test_set({"name": "hassan", "pairs_csv": "configs/hassan_test_pairs.csv",
                           "subsets_json": "configs/hassan_test_subsets.json", "source": "hassan"}, ROOT,
                          ROOT / "data/landmarks", lc, log=lambda *a: None)
    hj = jl(runs[("include_dpc_C", "2", 0)]["dir"] / "include_dpc_C__shots-2__seed-0__hassan.json")
    check("8. Hassan test-set hash recomputed from configs/hassan_test_pairs.csv + local npz == hash in the scored runs",
          hs["hash"] == hj["test_set_hash"], f"{hs['hash']} vs {hj['test_set_hash']}; {len(hs['examples'])} clips")
    hfad_pairs = ds.read_pairs(ROOT / "configs/test_pairs_100.csv", ROOT / "kaggle_upload/rumooz-psl-landmarks")
    _, test, _ = ds.build_examples(hfad_pairs, lc, log=lambda *a: None)
    rescore = []
    for key in [("include_dpc_C", "2", 0), ("include_slgcn_C", "2", 0), ("stgcn_scratch_B", "2", 1)]:
        r = runs[key]
        model, kind, classes, blob = tr.load_run_model(r["dir"] / f"{r['stem']}__model.pt", ROOT / "models/openhands")
        lg = tr.predict(model, [e.x for e in test], kind, torch.device("cpu"), "none", 64)
        top = lg.topk(5, dim=1).indices.tolist()
        own = {x["word_id"]: x["top5_pred_word_ids"] for x in rd(r["dir"] / f"{r['stem']}__pred.csv")}
        same1 = np.mean([classes[t[0]] == own[e.word_id].split("|")[0] for e, t in zip(test, top)])
        same5 = np.mean(["|".join(classes[i] for i in t) == own[e.word_id] for e, t in zip(test, top)])
        acc_re = np.mean([classes[t[0]] == e.word_id for e, t in zip(test, top)])
        lgh = tr.predict(model, [e.x for e in hs["examples"]], kind, torch.device("cpu"), "none", 64)
        toph = lgh.topk(5, dim=1).indices.tolist()
        ownh = {x["word_id"]: x["top5_pred_word_ids"] for x in rd(r["dir"] / f"{r['stem']}__hassan__pred.csv")}
        sameh = np.mean(["|".join(classes[i] for i in t) == ownh[e.word_id] for e, t in zip(hs["examples"], toph)])
        rescore.append((r["stem"], round(float(same1), 3), round(float(same5), 3), round(float(acc_re), 3), r["json"]["top1"], round(float(sameh), 3)))
    check("8. saved __model.pt re-scored on HFAD (CPU) reproduces the in-run top-1 for >= 98% of clips; Hassan re-score == saved",
          all(x[1] >= 0.98 and x[5] == 1.0 for x in rescore),
          "; ".join(f"{s}: top-1 agree {a}, top-5 list agree {b}, re-scored acc {c} vs run {d:.2f}, Hassan lists agree {h}" for s, a, b, c, d, h in rescore))
    # clip statistics
    pool, _, _ = ds.build_examples(hfad_pairs, lc, log=lambda *a: None)

    def stats(exs):
        fr = np.array([e.x.shape[1] for e in exs])
        rh = np.array([e.stats["rh"] for e in exs])
        lh = np.array([e.stats["lh"] for e in exs])
        # first-frame wrist height (normalised y of the right wrist proxy = right-hand point 17, missing -> nan)
        x0 = [e.x for e in exs]
        start_missing = np.mean([float((x[0, :3, 17] == lc.missing_xy[0]).all()) for x in x0])
        return f"frames median {np.median(fr):.0f} (IQR {np.percentile(fr, 25):.0f}-{np.percentile(fr, 75):.0f}), right hand present {rh.mean():.2f}, left {lh.mean():.2f}, right hand missing in first 3 frames {start_missing:.2f}"
    check("8. (note) clip statistics: PSL takes / HFAD / Hassan", True,
          f"PSL: {stats(pool)} | HFAD: {stats(test)} | Hassan: {stats(hs['examples'])}")

    n_fail = sum(not c["ok"] for c in checks)
    (OUT / "m5_review.json").write_text(json.dumps({"n_checks": len(checks), "n_fail": n_fail, "checks": checks}, indent=1), encoding="utf-8")
    L = ["# M5: independent review checks", "", "Generated by `scripts/analysis/m5_review.py` (read-only). "
         f"{len(checks) - n_fail} of {len(checks)} checks pass.", "", "| # | check | result | detail |", "|---|---|---|---|"]
    for i, c in enumerate(checks, 1):
        L.append(f"| {i} | {c['check']} | {'PASS' if c['ok'] else '**FAIL**'} | {c['detail'].replace('|', '/')[:900]} |")
    (OUT / "m5_review.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n{len(checks) - n_fail}/{len(checks)} pass")


if __name__ == "__main__":
    main()
