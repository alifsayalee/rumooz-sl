"""Independent integrity check of the M4 condition (d) results (read-only; writes results/analysis_review_m4m5/).

    .venv\\Scripts\\python scripts\\analysis\\m4_integrity.py

Checks (each prints PASS / FAIL and goes to m4_integrity.md / .json):
  1. Inventory: 12 grid runs (asl_stgcn, stgcn_scratch x shots 1, 2 x seeds 0-2), each with JSON, __pred.csv, __logits.npy;
     18 pilot runs (3 budgets). No __model.pt (weights were not saved).
  2. Per-run settings: commit, data hash, loader and training settings identical across runs AND equal to the M3 grid
     (same data hash afbaa05a4e01, same loader, same train settings, new M5 keys at their defaults = off).
  3. Numbers: top-1 / top-5 (all / full / clean) recomputed from __pred.csv AND from __logits.npy + class_order equal
     the run JSON; aggregate.csv / m4_final_aggregate.csv / FINDINGS_d.md table equal the recomputed means and sds.
  4. Same test as M3: every M4 __pred.csv lists the same 100 HFAD clips (word id + npz) in the same order as the M3
     __pred.csv files and configs/test_pairs_100.csv; class order = the 100 PSL word ids; asl_stgcn and stgcn_scratch
     train on the same dictionary takes for each shots x seed.
  5. In-run scratch reproduces M3: identical top-5 lists for every word, run by run.
  6. Pilot: scored only held-out dictionary takes (no HFAD file); selection reproduced.
  7. Pretraining: checkpoint sha256 = the one the grid log printed; checkpoint metadata (classes = the 250 GISLR signs of
     the mirror's train.csv, signer split, loader = M3 loader, commit); the mirror's train.csv has 94,477 rows /
     21 participants / 250 signs, all under train_landmark_files/<participant>/; no PSL / HFAD / Hassan name anywhere
     in it; the pretraining log / manifest read train.csv (not merged_train.csv); the local probe chunk's participants
     are GISLR participants; the ASL scripts never open a PSL / HFAD path.
  8. Loader code: dataset.prepare_clip / to_canvas / openhands_normalize / resample_time are textually identical at the
     M3 commit (2c2697f) and the M4 commit (7324f2a).
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
M4 = ROOT / "results/kaggle_rumooz-m4-grid/results"
GRID = M4 / "m4_grid"
PILOT = M4 / "m4_pilot"
M3GRID = ROOT / "results/kaggle_rumooz-m3-grid/results/m3_grid"
PRE = ROOT / "results/kaggle_rumooz-m4-asl-pretrain/asl_pretrain"
PROBE = ROOT / "results/kaggle_rumooz-m4-asl-probe/asl_probe"
GISLR_CSV = ROOT / "data/external/asl_signs/mirror_meta/asl-signs/train.csv"
OUT = ROOT / "results/analysis_review_m4m5"
CONDS, SHOTS, SEEDS = ["asl_stgcn", "stgcn_scratch"], ["1", "2"], [0, 1, 2]
M3_COMMIT, M4_COMMIT = "2c2697f", "7324f2a"

checks: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def jload(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def metrics_from_pred(rows: list[dict], sub_ids: dict) -> dict:
    out = {}
    for sub, suf in (("all", ""), ("full", "_full"), ("clean", "_clean")):
        keep = [r for r in rows if sub == "all" or r["word_id"] in sub_ids[sub]]
        out[f"top1{suf}"] = float(np.mean([r["top5_pred_word_ids"].split("|")[0] == r["word_id"] for r in keep]))
        out[f"top5{suf}"] = float(np.mean([r["word_id"] in r["top5_pred_word_ids"].split("|") for r in keep]))
        out[f"n_test{suf}"] = len(keep)
    return out


def metrics_from_logits(L: np.ndarray, classes: list[str], words: list[str], sub_ids: dict) -> dict:
    top = np.argsort(-L, axis=1, kind="stable")[:, :5]
    out = {}
    for sub, suf in (("all", ""), ("full", "_full"), ("clean", "_clean")):
        m = [i for i, w in enumerate(words) if sub == "all" or w in sub_ids[sub]]
        out[f"top1{suf}"] = float(np.mean([classes[top[i, 0]] == words[i] for i in m]))
        out[f"top5{suf}"] = float(np.mean([words[i] in [classes[j] for j in top[i]] for i in m]))
    return out


def func_src(commit: str, path: str, names: list[str]) -> dict[str, str]:
    src = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT).decode("utf-8")
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            out[node.name] = ast.get_source_segment(src, node)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = read_csv(ROOT / "configs/test_pairs_100.csv")
    words = [r["word_id"] for r in pairs]
    subs = jload(ROOT / "configs/test_subsets.json")
    sub_ids = {k: set(v) for k, v in subs.items() if isinstance(v, list)}
    hfad_name = {r["word_id"]: Path(r["hfad_path"].replace("\\", "/")).with_suffix(".npz").name for r in pairs}

    # ---- 1. inventory ----
    stems = [f"{c}__shots-{s}__seed-{sd}" for c in CONDS for s in SHOTS for sd in SEEDS]
    have = {p.stem for p in GRID.glob("*__shots-*__seed-*.json")}
    check("1. 12 grid run JSONs, exactly the expected set", have == set(stems), f"{len(have)} found")
    check("1. every run has __pred.csv and __logits.npy",
          all((GRID / f"{s}__pred.csv").exists() and (GRID / f"{s}__logits.npy").exists() for s in stems))
    models = list(M4.rglob("*__model.pt"))
    check("1. (note) no fine-tuned weights saved (__model.pt) in the M4 grid: Hassan scoring needs re-training",
          True, f"{len(models)} __model.pt files")
    pil = sorted(p.relative_to(PILOT).as_posix() for p in PILOT.glob("e*/*__shots-1__seed-*.json"))
    check("1. 18 pilot run JSONs (3 budgets x 2 conditions x 3 seeds)", len(pil) == 18, f"{len(pil)}")

    # ---- 2. settings ----
    runs = {s: jload(GRID / f"{s}.json") for s in stems}
    m3 = {f"{c}__shots-{s}__seed-{sd}": jload(M3GRID / f"{c}__shots-{s}__seed-{sd}.json")
          for c in ("stgcn_scratch", "include_stgcn", "include_dpc") for s in SHOTS for sd in SEEDS}
    for k in ("git_commit", "data_hash", "loader_cfg", "env", "device", "eval_pad", "n_classes", "n_test", "n_test_full",
              "n_test_clean", "class_order"):
        vals = {json.dumps(r.get(k), sort_keys=True) for r in runs.values()}
        check(f"2. identical '{k}' in all 12 runs", len(vals) == 1, next(iter(vals))[:120] if len(vals) == 1 else f"{len(vals)} variants")
    r0 = runs[stems[0]]
    m30 = m3["stgcn_scratch__shots-1__seed-0"]
    check("2. commit 7324f2a", r0["git_commit"] == M4_COMMIT, r0["git_commit"])
    check("2. data hash = M3 grid data hash", r0["data_hash"] == m30["data_hash"], f"{r0['data_hash']} vs {m30['data_hash']}")
    check("2. loader settings = M3 grid loader settings", r0["loader_cfg"] == m30["loader_cfg"], json.dumps(r0["loader_cfg"]))
    # train settings: same keys as M3 equal; new (M5) keys at TrainConfig defaults
    sys.path.insert(0, str(ROOT))
    from dataclasses import asdict

    from rumooz_ml import train as tr

    defaults = json.loads(json.dumps(asdict(tr.TrainConfig()), default=str))
    bad = []
    for s, r in runs.items():
        ref = m3[s.replace("asl_stgcn", "include_stgcn")]["train_cfg"]
        for k, v in r["train_cfg"].items():
            if k in ref:
                if ref[k] != v and k != "log_every":
                    bad.append((s, k, v, ref[k]))
            elif defaults.get(k) != v:
                bad.append((s, k, v, f"default {defaults.get(k)}"))
    check("2. train settings = M3 (include_stgcn / scratch) on every shared key; every M5-only key at its default (off)",
          not bad, str(bad[:4]))
    check("2. 200 epochs, n_train = 100 x shots, no skipped steps",
          all(r["train_cfg"]["epochs"] == 200 and r["n_train"] == 100 * int(r["shots"]) and not r["skipped_steps"]
              for r in runs.values()))
    check("2. asl_stgcn loads asl_stgcn/asl_stgcn.ckpt (250-class head dropped, strict), scratch loads nothing",
          all((r["load_info"].get("pretrained") is True and r["spec"]["ckpt"] == "asl_stgcn/asl_stgcn.ckpt"
               and r["load_info"].get("ckpt_classes") == 250 and not r["load_info"].get("unexpected")
               and set(r["load_info"]["missing"]) == {"decoder.classifier.weight", "decoder.classifier.bias"})
              if r["condition"] == "asl_stgcn" else (r["load_info"].get("pretrained") is False and r["spec"]["ckpt"] is None)
              for r in runs.values()))
    check("2. asl_stgcn uses the include_stgcn architecture config (same as include_stgcn / scratch in M3)",
          all(r["spec"]["config"] == m3["include_stgcn__shots-1__seed-0"]["spec"]["config"] for r in runs.values()))
    fl = max((r["train_loss_after"], s) for s, r in runs.items())
    check("2. every run fits its training set (eval-mode train loss < 0.5)", fl[0] < 0.5, f"worst {fl}")

    # ---- 3. numbers ----
    mism = []
    for s in stems:
        rows = read_csv(GRID / f"{s}__pred.csv")
        mp = metrics_from_pred(rows, sub_ids)
        ml = metrics_from_logits(np.load(GRID / f"{s}__logits.npy"), runs[s]["class_order"], [r["word_id"] for r in rows], sub_ids)
        for k, v in mp.items():
            if abs(v - runs[s][k]) > 1e-6:
                mism.append((s, k, "pred", v, runs[s][k]))
        for k, v in ml.items():
            if abs(v - runs[s][k]) > 1e-6:
                mism.append((s, k, "logits", v, runs[s][k]))
        for r in rows:
            if int(r["correct_top1"]) != int(r["top5_pred_word_ids"].split("|")[0] == r["word_id"]):
                mism.append((s, r["word_id"], "correct_top1 flag"))
    check("3. top-1/top-5 (all/full/clean) from __pred.csv AND from __logits.npy == run JSON", not mism, str(mism[:4]))
    agg_bad = []
    for name in (GRID / "aggregate.csv", M4 / "m4_final_aggregate.csv"):
        for a in read_csv(name):
            rs = [runs[f"{a['condition']}__shots-{a['shots']}__seed-{sd}"] for sd in SEEDS]
            for k in ("top1", "top5", "top1_clean", "top5_clean", "top1_full", "top5_full"):
                v = np.array([r[k] for r in rs])
                if name.name == "aggregate.csv":
                    m_, s_, tol = float(a[f"{k}_mean"]), float(a[f"{k}_sd"]), 1e-6
                else:  # m4_final_aggregate.csv: percent, rounded to 3 decimals, 'top1_all_*' naming
                    kk = k if "_" in k else f"{k}_all"
                    m_, s_, tol = float(a[f"{kk}_mean_pct"]) / 100, float(a[f"{kk}_sd_pct"]) / 100, 1e-5
                if abs(v.mean() - m_) > tol or abs(v.std(ddof=1) - s_) > tol:
                    agg_bad.append((name.name, a["condition"], a["shots"], k))
    check("3. aggregate.csv and m4_final_aggregate.csv mean/sd == recomputed from the 12 JSONs", not agg_bad, str(agg_bad[:3]))
    fd = (ROOT / "results/analysis_m4/FINDINGS_d.md").read_text(encoding="utf-8")
    want = []
    for c in ("asl_stgcn",):
        for s in SHOTS:
            rs = [runs[f"{c}__shots-{s}__seed-{sd}"] for sd in SEEDS]
            cells = []
            for k in ("top1", "top1_full", "top1_clean", "top5_clean"):
                v = 100 * np.array([r[k] for r in rs])
                cells.append(f"{v.mean():.1f} ± {v.std(ddof=1):.1f}")
            want.append(f"| {c} | {s} | " + " | ".join(cells) + " |")
    check("3. FINDINGS_d.md asl_stgcn table rows match the recomputed means ± sd", all(w in fd for w in want), " / ".join(want))
    m3agg = {(a["condition"], a["shots"]): a for a in read_csv(ROOT / "results/kaggle_rumooz-m3-grid/results/m3_final_aggregate.csv")}
    ref_rows = {"include_dpc": "| M3 include_dpc (best ISL) | 2 |", "include_stgcn": "| M3 include_stgcn (same architecture, ISL) | 2 |",
                "stgcn_scratch": "| M3 stgcn_scratch | 2 |"}
    okr = True
    det = []
    for c, prefix in ref_rows.items():
        a = m3agg[(c, "2")]
        cells = [f"{float(a['top1_all_mean_pct']):.1f}", f"{float(a['top1_full_mean_pct']):.1f}",
                 f"{float(a['top1_clean_mean_pct']):.1f}", f"{float(a['top5_clean_mean_pct']):.1f}"]
        line = prefix + " " + " | ".join(cells) + " |"
        okr &= line in fd
        det.append(line)
    check("3. FINDINGS_d.md M3 reference rows match m3_final_aggregate.csv", okr, " / ".join(det))

    # ---- 4. same test as M3 ----
    order_ok, npz_ok = True, True
    for s in stems:
        rows = read_csv(GRID / f"{s}__pred.csv")
        ref = read_csv(M3GRID / f"{s.replace('asl_stgcn', 'include_stgcn')}__pred.csv")
        order_ok &= [r["word_id"] for r in rows] == [r["word_id"] for r in ref] == words
        npz_ok &= [r["npz"] for r in rows] == [r["npz"] for r in ref] == [hfad_name[w] for w in words]
    check("4. every M4 __pred.csv: same 100 HFAD clips, same order, as M3 and test_pairs_100.csv", order_ok and npz_ok)
    co = r0["class_order"]
    check("4. class order = the 100 PSL word ids sorted (len, id), as train_grid builds it",
          co == sorted(words, key=lambda w: (len(w), w)) and len(set(co)) == 100)
    same_takes = all(runs[f"asl_stgcn__shots-{s}__seed-{sd}"]["train_clips"] == runs[f"stgcn_scratch__shots-{s}__seed-{sd}"]["train_clips"]
                     for s in SHOTS for sd in SEEDS)
    check("4. asl_stgcn and stgcn_scratch train on the same dictionary takes for each shots x seed", same_takes)
    tc = runs["asl_stgcn__shots-2__seed-0"]["train_clips"]
    check("4. 2-shot = both takes of each of the 100 dictionary videos (200 clips, no HFAD / Hassan file)",
          len(tc) == 200 and len({t.split("#")[0] for t in tc}) == 100 and not any(re.search(r"hfad|hassan", t, re.I) for t in tc))

    # ---- 5. scratch reproduces M3 ----
    diff_words = {}
    for s in SHOTS:
        for sd in SEEDS:
            a = read_csv(GRID / f"stgcn_scratch__shots-{s}__seed-{sd}__pred.csv")
            b = read_csv(M3GRID / f"stgcn_scratch__shots-{s}__seed-{sd}__pred.csv")
            d = sum(x["top5_pred_word_ids"] != y["top5_pred_word_ids"] for x, y in zip(a, b))
            diff_words[f"{s}/{sd}"] = d
    check("5. in-run stgcn_scratch == M3 stgcn_scratch (identical top-5 lists for all 100 words, every run)",
          not any(diff_words.values()), str(diff_words))
    lossd = max(abs(runs[f"stgcn_scratch__shots-{s}__seed-{sd}"]["train_loss_after"] - m3[f"stgcn_scratch__shots-{s}__seed-{sd}"]["train_loss_after"])
                for s in SHOTS for sd in SEEDS)
    check("5. in-run stgcn_scratch training losses == M3 (max |diff| of eval-mode train loss)", lossd < 1e-6, f"{lossd:.2e}")

    # ---- 6. pilot ----
    sel = jload(M4 / "m4_selection.json")
    hf, rec, n_t = [], True, set()
    for c in CONDS:
        means = {}
        for b in (30, 100, 200):
            v = []
            for sd in SEEDS:
                j = jload(PILOT / f"e{b}/{c}__shots-1__seed-{sd}.json")
                v.append(100 * j["top1"])
                n_t.add(j["n_test"])
                rec &= j["train_cfg"]["epochs"] == b and j["loader_cfg"] == r0["loader_cfg"]
                for r in read_csv(PILOT / f"e{b}/{c}__shots-1__seed-{sd}__pred.csv"):
                    if re.search(r"hfad|hassan", r["npz"], re.I):
                        hf.append(r["npz"])
                trn = {t.split("#")[0] + "#" + t.split("#")[1] for t in j["train_clips"]}
                tst = {r["npz"] for r in read_csv(PILOT / f"e{b}/{c}__shots-1__seed-{sd}__pred.csv")}
                rec &= not any(re.search(r"hfad", t, re.I) for t in trn) and all(t.endswith(".npz") for t in tst)
            means[b] = float(np.mean(v))
            rec &= abs(means[b] - sel["conditions"][c]["budgets"][str(b)]["mean_top1_pct"]) < 1e-6
        best = max(means.values())
        rec &= min(b for b in means if best - means[b] <= 1.0 + 1e-9) == sel["chosen_epochs"][c]
    check("6. pilot never scored an HFAD / Hassan clip (only held-out dictionary takes)", not hf, f"n_test={sorted(n_t)}")
    check("6. epoch selection reproduced from the 18 pilot JSONs (same loader, epochs as labelled)", rec, str(sel["chosen_epochs"]))

    # ---- 7. pretraining provenance / leakage ----
    sha = hashlib.sha256((PRE / "asl_stgcn/asl_stgcn.ckpt").read_bytes()).hexdigest()
    log = (ROOT / "results/kaggle_rumooz-m4-grid/rumooz-m4-grid.log").read_text(encoding="utf-8")
    m = re.search(r"checkpoint asl_stgcn: (\S+) .*?sha256 ([0-9a-f]+)", log)
    check("7. local asl_stgcn.ckpt sha256 matches the prefix printed by the M4 grid session",
          bool(m) and sha.startswith(m.group(2)), f"{sha[:16]} vs {m.group(2) if m else None}; source {m.group(1) if m else None}")
    loc = ROOT / "models/openhands/asl_stgcn/asl_stgcn.ckpt"
    check("7. models/openhands/asl_stgcn/asl_stgcn.ckpt is the same file", loc.exists() and hashlib.sha256(loc.read_bytes()).hexdigest() == sha)
    import torch

    ck = torch.load(PRE / "asl_stgcn/asl_stgcn.ckpt", map_location="cpu", weights_only=False)
    g = read_csv(GISLR_CSV)
    signs = sorted({r["sign"] for r in g})
    parts = sorted({r["participant_id"] for r in g})
    check("7. mirror train.csv: 94,477 rows, 21 participants, 250 signs, every path train_landmark_files/<participant>/<sequence>.parquet",
          len(g) == 94477 and len(parts) == 21 and len(signs) == 250
          and all(r["path"] == f"train_landmark_files/{r['participant_id']}/{r['sequence_id']}.parquet" for r in g))
    check("7. checkpoint classes == the 250 signs of that train.csv (sorted)", ck["classes"] == signs)
    check("7. checkpoint: commit 7324f2a, signer split (3 GISLR val signers), loader = M3 loader",
          ck["git_commit"] == M4_COMMIT and set(ck["split"]["val_signers"]) <= set(parts)
          and ck["loader"]["missing_xy"] == r0["loader_cfg"]["missing_xy"] and abs(ck["loader"]["canvas_aspect"] - r0["loader_cfg"]["canvas_aspect"]) < 1e-6
          and ck["loader"]["target_fps"] == r0["loader_cfg"]["target_fps"] and ck["loader"]["max_gap_s"] == r0["loader_cfg"]["max_gap_s"],
          f"val {ck['split']['val_signers']}, best epoch {ck['epoch']}, val top-1 {100 * ck['val_top1']:.2f}")
    bad_names = [r["path"] for r in g if re.search(r"hfad|psl|hassan|pk-|rumooz", r["path"] + r["sign"], re.I)]
    check("7. no PSL / HFAD / Hassan name in any GISLR train.csv row", not bad_names, str(bad_names[:3]))
    dr = jload(PRE / "data_report.json")
    check("7. pretraining read the mirror's asl-signs/train.csv (not merged_train.csv): 94,477 sequences, 0 missing, 0 errors",
          dr["manifest"]["train_csv"].endswith("asl-signs/train.csv") and dr["manifest"]["n_rows_csv"] == 94477
          and dr["n_sequences"] == 94477 and dr["manifest"]["n_missing_files"] == 0 and dr["manifest"]["n_errors_this_session"] == 0,
          dr["manifest"]["train_csv"])
    check("7. per-signer stats cover exactly the 21 GISLR participants", sorted(dr["signers"]) == parts)
    with np.load(PROBE / "asl_prep_chunk_000.npz", allow_pickle=False) as z:
        pp = set(map(str, z["pid"]))
        nseq = len(z["pid"])
    check("7. local probe chunk: participants are GISLR participants", pp <= set(parts), f"{nseq} sequences, {len(pp)} participants")
    code_hits = {}
    for f in ("scripts/asl_prep.py", "scripts/asl_pretrain.py", "rumooz_ml/asl_data.py"):
        src = subprocess.check_output(["git", "show", f"{M4_COMMIT}:{f}"], cwd=ROOT).decode("utf-8")
        tree = ast.parse(src)
        # string constants outside docstrings that look like PSL / HFAD paths
        hits = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 200:
                if re.search(r"landmarks|hfad|psl_dictionary|hassan|test_pairs", node.value, re.I):
                    hits.append(node.value)
        code_hits[f] = hits
    check("7. ASL prep / pretrain code at 7324f2a has no string constant pointing at PSL / HFAD / Hassan data",
          not any(code_hits.values()), json.dumps(code_hits)[:200])

    # ---- 8. loader code identical M3 vs M4 commit ----
    fn = ["prepare_clip", "to_canvas", "openhands_normalize", "resample_time", "interpolate_hand_gaps", "interpolate_gaps",
          "LoaderConfig", "load_npz", "geometry", "hand_rates"]
    a, b = func_src(M3_COMMIT, "rumooz_ml/dataset.py", fn), func_src(M4_COMMIT, "rumooz_ml/dataset.py", fn)
    check("8. dataset.py loader functions identical at 2c2697f (M3) and 7324f2a (M4)", a == b and len(a) == len(fn),
          ", ".join(k for k in fn if a.get(k) != b.get(k)) or "all identical")
    a, b = func_src(M3_COMMIT, "rumooz_ml/openhands_compat.py", ["build_model", "load_pretrained", "strict_load"]), \
        func_src(M4_COMMIT, "rumooz_ml/openhands_compat.py", ["build_model", "load_pretrained", "strict_load"])
    check("8. openhands_compat build_model / load_pretrained / strict_load identical at M3 and M4 commits", a == b)

    n_fail = sum(not c["ok"] for c in checks)
    (OUT / "m4_integrity.json").write_text(json.dumps({"n_checks": len(checks), "n_fail": n_fail, "checks": checks}, indent=1),
                                           encoding="utf-8")
    L = ["# M4 condition (d): independent integrity check", "",
         "Generated by `scripts/analysis/m4_integrity.py` (read-only). "
         f"{len(checks) - n_fail} of {len(checks)} checks pass.", "", "| # | check | result | detail |", "|---|---|---|---|"]
    for i, c in enumerate(checks, 1):
        L.append(f"| {i} | {c['check']} | {'PASS' if c['ok'] else '**FAIL**'} | {c['detail'].replace('|', '/')[:220]} |")
    (OUT / "m4_integrity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n{len(checks) - n_fail}/{len(checks)} pass")


if __name__ == "__main__":
    main()
