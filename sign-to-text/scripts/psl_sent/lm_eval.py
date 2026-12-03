r"""Greedy reading next to the word-order model (shallow fusion, rumooz_ml/psl_sent/lm_decode.py) for saved stage-B
models. CPU, one clip at a time.

Tuning (once, on a development set that is not reported as a test):
    .venv\Scripts\python -I scripts\psl_sent\lm_eval.py --runs <runs> --lm data/sentences/psl_lm_v0.npz --dev \
        [--tune-model B1_R1_seed0] [--dev-seed 20261217]
  300 new stitched sentences made like stitched test A (scripts/analysis/psl_sent_b_stitched_test.py: written
  sentences of the pool of seed 1 that are not in the pool of seed 0, stitched from training clips, no augmentation)
  with the random seed --dev-seed instead of 20261203, and no sentence in common with tests A or B. Grid alpha
  {0.2, 0.4, 0.6, 0.8, 1.0} x beta {0, 0.5, 1.0}, beam 8; the best WER wins (ties: more exact, then smaller alpha,
  then smaller beta). Writes dev_grid.json / dev_grid.md.

Report (with the frozen values):
    .venv\Scripts\python -I scripts\psl_sent\lm_eval.py --runs <runs> --models B1_R1_seed0,B0_seed0 \
        --lm data/sentences/psl_lm_v0.npz --alpha A --beta B [--beam 8]
  Tests: A and B (stitched, built exactly as the analysis script builds them, same seed), test 2 (the run's
  decoded.jsonl rows test == "test2"; arm B0 has none: its "cslr" rows of the test-2 clips of all 14 sentences),
  test 1 (rows "test1", arm B1 only), test 5 (rows "test5"), test 6 (built as c_eval_saved.py builds it: the run's
  set, B0 = all 14 sentences). For tests 1, 2, 5 the greedy output is compared with the stored `hyp`.
  Columns: greedy, beam 8 without the word-order model (alpha 0), and fused. Writes lm_eval.json / lm_eval.md and
  lm_eval_rows.jsonl in --out.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from b_predict import load_model  # noqa: E402
from c_train_run import read_lists, test6_items  # noqa: E402
from rumooz_ml.metrics import EditCounts, edit_counts  # noqa: E402
from rumooz_ml.psl_sent.b_data import B_FOLDS, WHOLE_VIDEO_FLAGS, pack_columns  # noqa: E402
from rumooz_ml.psl_sent.c_compose import PIECES, run_test2_keys  # noqa: E402
from rumooz_ml.psl_sent.compose import compose  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.lm import NGramLM  # noqa: E402
from rumooz_ml.psl_sent.lm_decode import beam_search, greedy, prune  # noqa: E402
from rumooz_ml.psl_sent.model import greedy_decode  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.tight import tight_cut_raw  # noqa: E402

PACK = ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
STITCH_SEED = 20261203   # the analysis script's seed (tests A and B)
DEV_SEED = 20261217      # the development set's seed
ALPHAS, BETAS = (0.2, 0.4, 0.6, 0.8, 1.0), (0.0, 0.5, 1.0)
MAX_FRAMES = 600         # the analysis script skips longer stitched sentences


# ------------------------------------------------------------------ stitched sets (copy of the analysis script)
class Stitcher:
    def __init__(self, pack: PointsPack, cols, t5):
        self.pack = pack
        self.t5 = t5
        held = {i["clip_id"] for i in t5["items"]}
        self.by_lemma: dict[str, list[str]] = {}
        for k, s, lem, fl in zip(cols["key"], cols["source"], cols["lemma"], cols["flags"]):
            k, s, lem = str(k), str(s), str(lem)
            if s not in ("dict", "hfad") or k in held:
                continue
            if {f.split(":")[0] for f in str(fl).split(";") if f} & set(WHOLE_VIDEO_FLAGS):
                continue
            self.by_lemma.setdefault(lem, []).append(k)
        self.cache: dict = {}

    def clip(self, k):
        if k not in self.cache:
            raw = self.pack.raw(k)
            c = prepare(raw)
            tc = tight_cut_raw(raw)
            self.cache[k] = (c, None if tc.fallback else (c.prepared.to25(tc.start), c.prepared.to25(tc.end)))
        return self.cache[k]

    def stitch(self, keys):
        cl = [self.clip(k) for k in keys]
        tight = {c.key: t for c, t in cl}
        return to_features(compose([c for c, _ in cl], "tight_smooth", None, tight=tight))

    @staticmethod
    def pool(seed):
        with gzip.open(ROOT / f"configs/psl_sent/b_pools/b_pool_seed{seed}.json.gz", "rt", encoding="utf-8") as f:
            return [tuple(s) for s in json.load(f)["sentences"]]

    def draws(self, n: int, dev_seed: int | None = None):
        """(test A, test B, dev) as lists of (ref, clip keys). A and B exactly as the analysis script (same rng
        order); dev with its own rng, excluding every sentence of A and B."""
        rng = np.random.default_rng(STITCH_SEED)
        p0 = set(self.pool(0))
        bl = self.by_lemma
        cand = [s for s in dict.fromkeys(self.pool(1)) if s not in p0 and len(s) >= 2 and all(t in bl for t in s)]
        test_a = []
        for i in rng.permutation(len(cand))[:n]:
            s = cand[int(i)]
            test_a.append((list(s), [bl[t][int(rng.integers(len(bl[t])))] for t in s]))
        items = self.t5["items"]
        test_b = []
        for _ in range(n):
            idx = rng.choice(len(items), size=int(rng.integers(2, 6)), replace=False)
            test_b.append(([items[int(j)]["lemma"] for j in idx], [items[int(j)]["clip_id"] for j in idx]))
        dev = []
        if dev_seed is not None:
            used = {tuple(r) for r, _ in test_a} | {tuple(r) for r, _ in test_b}
            rd = np.random.default_rng(dev_seed)
            for i in rd.permutation(len(cand)):
                if len(dev) >= n:
                    break
                s = cand[int(i)]
                if s in used:
                    continue
                dev.append((list(s), [bl[t][int(rd.integers(len(bl[t])))] for t in s]))
        return test_a, test_b, dev, len(cand)


# ------------------------------------------------------------------ running a model
@torch.no_grad()
def forward(model, feats):
    logits, ol = model(torch.from_numpy(feats)[None], torch.tensor([len(feats)]))
    g = greedy_decode(logits, ol)[0]
    lp = torch.log_softmax(logits[0, : int(ol[0])].float(), -1).numpy()
    return g, lp


def score(rows, key):
    c, exact, empty = EditCounts(), 0, 0
    for r in rows:
        c = c + edit_counts(r["ref"], r[key])
        exact += r[key] == r["ref"]
        empty += not r[key]
    n = len(rows)
    return {"n": n, "wer": c.wer if c.ref_len else None, "errors": c.errors, "ref_words": c.ref_len,
            "exact": exact, "exact_share": exact / n if n else None, "no_answer": empty}


def run_set(model, tokens, items, lm, configs, stored=None, timing=None, topk=20):
    """items: (id, ref, feats). configs: name -> dict(beam, alpha, beta, mode). Returns rows."""
    rows = []
    for cid, ref, feats in items:
        t0 = time.perf_counter()
        g, lp = forward(model, feats)
        t1 = time.perf_counter()
        pr = prune(lp, topk)
        row = {"id": cid, "ref": list(ref), "n_frames": len(feats), "greedy": [tokens[i - 1] for i in g]}
        if stored is not None:
            row["stored"] = stored[cid]
        row["max_beam1_is_greedy"] = beam_search(pruned=pr, beam=1, mode="max") == g
        row["sum_beam1_is_greedy"] = beam_search(pruned=pr, beam=1, mode="sum") == g
        for name, cf in configs.items():
            t2 = time.perf_counter()
            out = beam_search(pruned=pr, lm=lm, **cf)
            if timing is not None:
                timing.setdefault(name, []).append(time.perf_counter() - t2)
            row[name] = [tokens[i - 1] for i in out]
        if timing is not None:
            timing.setdefault("forward", []).append(t1 - t0)
        rows.append(row)
    return rows


def fmt(s):
    return "n/a" if s["wer"] is None else f"{100 * s['wer']:.1f} / {100 * s['exact_share']:.1f}"


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--models", default="B1_R1_seed0,B0_seed0")
    ap.add_argument("--lm", required=True)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--dev", action="store_true", help="tune alpha / beta on the development set only")
    ap.add_argument("--tune-model", default="B1_R1_seed0")
    ap.add_argument("--dev-seed", type=int, default=DEV_SEED)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--points", default=str(PACK))
    ap.add_argument("--folds-dir", default=str(ROOT / B_FOLDS))
    ap.add_argument("--pieces", default=str(ROOT / PIECES))
    ap.add_argument("--out", default=str(ROOT / "results/psl_sent_lm_v0"))
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lm = NGramLM.load(a.lm)
    print(f"word-order model {a.lm}: {len(lm.tri_keys):,} trigram types, held-back perplexity "
          f"{lm.meta.get('heldout_perplexity', float('nan')):.2f}", flush=True)
    cols = pack_columns(a.points)
    pack = PointsPack(str(a.points))
    sets, t2, t5 = read_lists(argparse.Namespace(folds_dir=a.folds_dir))
    st = Stitcher(pack, cols, t5)
    test_a, test_b, dev, n_cand = st.draws(a.n, a.dev_seed if a.dev else None)
    print(f"stitched: {n_cand} candidate sentences; A {len(test_a)}, B {len(test_b)}"
          + (f", dev {len(dev)} (seed {a.dev_seed}, none in A or B)" if a.dev else ""), flush=True)

    def stitched_items(draw, tag):
        items, skipped = [], 0
        for i, (ref, keys) in enumerate(draw):
            f = st.stitch(keys)
            if len(f) > MAX_FRAMES:
                skipped += 1
                continue
            items.append((f"{tag}/{i:03d}", ref, f))
        return items, skipped

    if a.dev:
        model, tokens, settings = load_model(Path(a.runs) / a.tune_model)
        lm.check_tokens(tokens)
        assert settings.get("seed") == 0
        items, skipped = stitched_items(dev, "dev")
        st.cache.clear()
        print(f"dev: {len(items)} sentences ({skipped} longer than {MAX_FRAMES} frames left out), "
              f"{np.mean([len(r) for _, r, _ in items]):.2f} signs on average", flush=True)
        prs, rows = [], []
        for cid, ref, feats in items:
            g, lp = forward(model, feats)
            prs.append(prune(lp, a.topk))
            rows.append({"id": cid, "ref": list(ref), "greedy": [tokens[i - 1] for i in g]})
        grid = {"greedy": score(rows, "greedy")}
        for r, pr in zip(rows, prs):
            r["beam_a0"] = [tokens[i - 1] for i in beam_search(pruned=pr, beam=a.beam)]
        grid["beam8_alpha0"] = score(rows, "beam_a0")
        res = []
        for al in ALPHAS:
            for be in BETAS:
                t0 = time.perf_counter()
                for r, pr in zip(rows, prs):
                    r["f"] = [tokens[i - 1] for i in beam_search(pruned=pr, lm=lm, alpha=al, beta=be, beam=a.beam)]
                s = score(rows, "f")
                s.update(alpha=al, beta=be, seconds_per_clip=(time.perf_counter() - t0) / len(rows))
                res.append(s)
                print(f"  alpha {al} beta {be}: WER {100 * s['wer']:.2f}%  exact {100 * s['exact_share']:.1f}%  "
                      f"({1000 * s['seconds_per_clip']:.0f} ms/clip)", flush=True)
        best = min(res, key=lambda s: (s["errors"], -s["exact"], s["alpha"], s["beta"]))
        print(f"dev greedy: WER {100 * grid['greedy']['wer']:.2f}% exact {100 * grid['greedy']['exact_share']:.1f}%; "
              f"beam {a.beam} alpha 0: WER {100 * grid['beam8_alpha0']['wer']:.2f}%; BEST alpha {best['alpha']} "
              f"beta {best['beta']}: WER {100 * best['wer']:.2f}% exact {100 * best['exact_share']:.1f}%")
        rep = {"model": a.tune_model, "dev_seed": a.dev_seed, "n": len(rows), "skipped_long": skipped,
               "beam": a.beam, "topk": a.topk, "lm": Path(a.lm).name, "greedy": grid["greedy"],
               "beam_alpha0": grid["beam8_alpha0"], "grid": res, "best": {"alpha": best["alpha"], "beta": best["beta"]}}
        (out / "dev_grid.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        md = [f"# Development grid ({a.tune_model}, {len(rows)} stitched sentences, seed {a.dev_seed}, beam {a.beam})",
              "", f"greedy WER / exact %: {fmt(grid['greedy'])}; beam {a.beam} alpha 0: {fmt(grid['beam8_alpha0'])}",
              "", "| alpha | beta | WER % | exact % |", "|---|---|---|---|"]
        md += [f"| {s['alpha']} | {s['beta']} | {100 * s['wer']:.2f} | {100 * s['exact_share']:.1f} |" for s in res]
        md += ["", f"Chosen: alpha {best['alpha']}, beta {best['beta']}"]
        (out / "dev_grid.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        return 0

    if a.alpha is None or a.beta is None:
        raise SystemExit("give --alpha and --beta (frozen from the development grid) or --dev")
    configs = {"beam_a0": {"beam": a.beam, "alpha": 0.0, "beta": 0.0},
               "fused": {"beam": a.beam, "alpha": a.alpha, "beta": a.beta}}
    models = {}
    for m in [x.strip() for x in a.models.split(",") if x.strip()]:
        model, tokens, settings = load_model(Path(a.runs) / m)
        lm.check_tokens(tokens)
        dec = [json.loads(line) for line in open(Path(a.runs) / m / "decoded.jsonl", encoding="utf-8")]
        models[m] = (model, tokens, settings, dec)
    results: dict = {m: {} for m in models}
    timing: dict = {}
    allrows = []

    def record(m, test, rows, note=""):
        r = {"greedy": score(rows, "greedy"), "beam_a0": score(rows, "beam_a0"), "fused": score(rows, "fused"),
             "note": note, "max_beam1_equals_greedy": sum(x["max_beam1_is_greedy"] for x in rows),
             "sum_beam1_equals_greedy": sum(x["sum_beam1_is_greedy"] for x in rows)}
        if rows and "stored" in rows[0]:
            r["greedy_equals_stored"] = sum(x["greedy"] == x["stored"] for x in rows)
        results[m][test] = r
        for x in rows:
            allrows.append({"model": m, "test": test, **x})
        print(f"{m} {test} ({len(rows)}): greedy {fmt(r['greedy'])} | beam a0 {fmt(r['beam_a0'])} | fused "
              f"{fmt(r['fused'])}" + (f" | greedy = stored {r['greedy_equals_stored']}/{len(rows)}"
                                       if "greedy_equals_stored" in r else ""), flush=True)

    # stitched A and B (seed-0 models only)
    for tag, draw in (("A", test_a), ("B", test_b)):
        items, skipped = stitched_items(draw, tag)
        for m, (model, tokens, settings, _) in models.items():
            if settings.get("seed") != 0:
                continue
            record(m, f"stitched {tag}", run_set(model, tokens, items, lm, configs, timing=timing, topk=a.topk),
                   f"{skipped} longer than {MAX_FRAMES} frames left out")
        del items
    st.cache.clear()

    # tests 1, 2, 5 from decoded.jsonl
    feats_cache: dict = {}

    def clip_feats(k):
        if k not in feats_cache:
            feats_cache[k] = to_features(prepare(pack.raw(k)).seq)
        return feats_cache[k]

    for m, (model, tokens, settings, dec) in models.items():
        groups = {}
        if settings.get("arm") == "B0":
            t2k = run_test2_keys(sets, t2, None)
            groups["test2"] = ([r for r in dec if r["test"] == "cslr" and r["id"] in t2k],
                               "arm B0: its 'cslr' rows of the test-2 clips of all 14 sentences")
        else:
            groups["test2"] = ([r for r in dec if r["test"] == "test2"], "")
            groups["test1"] = ([r for r in dec if r["test"] == "test1"], "")
        groups["test5"] = ([r for r in dec if r["test"] == "test5"], "")
        for test, (rs, note) in groups.items():
            items = [(r["id"], r["ref"], clip_feats(r["id"])) for r in rs]
            stored = {r["id"]: r["hyp"] for r in rs}
            record(m, test, run_set(model, tokens, items, lm, configs, stored=stored, timing=timing, topk=a.topk), note)
    feats_cache.clear()

    # test 6
    for m, (model, tokens, settings, _) in models.items():
        rset = settings.get("set") if settings.get("arm") != "B0" else None
        items = [(it["id"], it["ref"], to_features(it["seq"]))
                 for it in test6_items(str(a.points), a.pieces, sets, t2, rset, pack=pack)]
        record(m, "test6", run_set(model, tokens, items, lm, configs, timing=timing, topk=a.topk),
               f"set {rset or 'ALL (arm B0)'}")

    tm = {k: {"mean_ms": 1000 * float(np.mean(v)), "median_ms": 1000 * float(np.median(v)),
              "max_ms": 1000 * float(np.max(v)), "clips": len(v)} for k, v in timing.items()}
    rep = {"lm": Path(a.lm).name, "alpha": a.alpha, "beta": a.beta, "beam": a.beam, "topk": a.topk,
           "runs": a.runs, "results": results, "timing": tm}
    (out / "lm_eval.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    with open(out / "lm_eval_rows.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in allrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = [f"# Greedy vs word-order model (alpha {a.alpha}, beta {a.beta}, beam {a.beam}, top {a.topk} per step)", "",
          "Cells: WER % / exactly right %. 'beam a0' = the same beam search without the word-order model.", "",
          "| model | test | n | greedy | beam a0 | fused | greedy = stored hyp | note |",
          "|---|---|---|---|---|---|---|---|"]
    for m, tests in results.items():
        for test, r in tests.items():
            eq = f"{r['greedy_equals_stored']}/{r['greedy']['n']}" if "greedy_equals_stored" in r else "-"
            md.append(f"| {m} | {test} | {r['greedy']['n']} | {fmt(r['greedy'])} | {fmt(r['beam_a0'])} | "
                      f"{fmt(r['fused'])} | {eq} | {r['note']} |")
    md += ["", "Time per clip (CPU, ms): " + "; ".join(f"{k} mean {v['mean_ms']:.0f}, median {v['median_ms']:.0f}, "
                                                        f"max {v['max_ms']:.0f}" for k, v in tm.items())]
    (out / "lm_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
