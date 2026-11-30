r"""Phone-gap diagnostic (docs/ml/PHONE_GAP_PLAN.md §5-§6): score one set's transformed clips with the six saved
`ctrl` models, LOCALLY (CPU, one clip at a time). Every variant of the set's arm is scored in the same run, the
unchanged clips included, so every comparison is local against local (the saved models are half precision).

    .venv\Scripts\python -I scripts\gap_score.py --set hfad            (forward arm; likewise hassan, p205)
    .venv\Scripts\python -I scripts\gap_score.py --set paksign         (reverse arm: PakSign plan Addendum 7)
    .venv\Scripts\python -I scripts\gap_score.py --set dict3 --plumbing --seeds 0 --out <tmp>   (plumbing only)

A test set (hfad, hassan, p205, paksign) is refused unless gap_common.check_frozen passes (Addendum 1 in the plan,
Addendum 7 in the PakSign plan) AND gap_common.scoring_guards finds nothing: only the frozen params.json; no change to
tracked files; both plan files committed at HEAD as they are on disk; no earlier output of that set in --out (scored
once, no overwrite); every frozen code file (scripts/, configs/, tests/, rumooz_ml/) at its frozen hash in HEAD.
`dict3` (three dictionary TRAINING videos) needs --plumbing and is never analysed.

Writes to --out, per seed s:
  <set>__seed-<s>.npz       logits__<variant>: (draws, clips, 100) float32; names, words, class_order
  <set>__seed-<s>__pred.csv variant, draw, npz, word_id, rank of the true word, top-1 word
  <set>__seed-<s>.json      model file sha256, params sha256, loader settings, code commit, clip counts, and per variant the
                            trim range R1 actually used
"""
from __future__ import annotations

import csv
import gc as pygc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gap_common as gc  # noqa: E402


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def blob_cfgs(seeds) -> tuple[dict, dict]:
    """(loader_cfg, train_cfg) shared by all the models; refuses if they differ."""
    import torch

    lc, tc = None, None
    for s in seeds:
        b = torch.load(str(gc.model_path(s)), map_location="cpu", weights_only=False)
        l, t = b.get("loader_cfg"), {k: b["train_cfg"].get(k) for k in ("eval_pad", "fixed_len")}
        if lc is None:
            lc, tc = l, t
        elif l != lc or t != tc:
            raise SystemExit(f"refusing: model seed {s} has other loader / eval settings")
        del b
    return lc, tc


def build_inputs(name: str, P: dict, cfg) -> tuple[list, list[dict], dict]:
    """[(variant, draw, clip index, tensor)], rows, trims {variant: {npz: range}}: the range R1 ACTUALLY cut in each
    variant that trims (in "all" it is taken on the smoothed clip), for the record."""
    items, trims = [], {}
    rows = gc.set_rows(name)
    for v, k, i, r, c, info in gc.transformed_clips(name, P):
        if len(c["xy"]) < 2:
            raise SystemExit(f"refusing: {name} {v} draw {k} clip {r['npz_path']} has {len(c['xy'])} frames")
        items.append((v, k, i, gc.prepare(c, cfg)))
        if "trim" in info:
            trims.setdefault(v, {})[r["npz_path"]] = info["trim"]
    return items, rows, trims


def score(name: str, seeds, out: Path, params_path: Path = gc.PARAMS, plumbing: bool = False) -> None:
    if name == gc.PLUMB and not plumbing:
        raise SystemExit("dict3 is the plumbing set: pass --plumbing")
    if name != gc.PLUMB:
        if plumbing:
            raise SystemExit("--plumbing is for dict3 only")
        frozen = gc.check_frozen()
        probs = gc.scoring_guards(name, out, params_path, frozen)
        if probs:
            raise SystemExit("refusing to score " + name + ": " + "; ".join(probs))
    import torch

    from rumooz_ml.train import load_run_model, predict

    torch.set_num_threads(4)
    P = gc.load_params(params_path)
    lc, tc = blob_cfgs(seeds)
    cfg = gc.loader_cfg(lc)
    if {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()} != P["loader"]:
        raise SystemExit(f"refusing: the models' loader {cfg.__dict__} is not the calibration loader {P['loader']}")
    t0 = time.time()
    items, rows, trims = build_inputs(name, P, cfg)
    if name in gc.EXPECTED_N and len(rows) != gc.EXPECTED_N[name]:
        raise SystemExit(f"refusing: {name} has {len(rows)} clips, expected {gc.EXPECTED_N[name]}")
    print(f"[gap_score] {name}: {len(rows)} clips, {len(items)} transformed inputs in {time.time() - t0:.0f}s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    V = gc.variants(name)
    names = [r["npz_path"] for r in rows]
    words = [r["word_id"] for r in rows]
    for s in seeds:
        mp = gc.model_path(s)
        model, kind, classes, _ = load_run_model(mp, gc.MODELS_ROOT)
        cid = {c: j for j, c in enumerate(classes)}
        lg = predict(model, [x for *_, x in items], kind, "cpu", tc["eval_pad"] or "none", tc["fixed_len"] or 64).numpy()
        if not np.isfinite(lg).all():
            raise SystemExit(f"refusing: non-finite logits (seed {s})")
        arrs = {}
        for v, steps in V.items():
            K = gc.n_draws(steps)
            a = np.full((K, len(rows), len(classes)), np.nan, np.float32)
            for (vv, k, i, _), z in zip(items, lg):
                if vv == v:
                    a[k, i] = z
            if not np.isfinite(a).all():
                raise SystemExit(f"internal: variant {v} incomplete")
            arrs[f"logits__{v}"] = a
        stem = f"{name}__seed-{s}"
        np.savez(out / f"{stem}.npz", names=np.array(names), words=np.array(words), class_order=np.array(classes),
                 **arrs)
        with open(out / f"{stem}__pred.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["variant", "draw", "npz", "word_id", "rank", "top1_word_id"])
            for (v, k, i, _), z in zip(items, lg):
                y = cid[words[i]]
                w.writerow([v, k, names[i], words[i], int((z > z[y]).sum()) + 1, classes[int(np.argmax(z))]])
        meta = {"set": name, "seed": s, "model_file": mp.relative_to(gc.ROOT).as_posix(), "model_sha256": sha256(mp),
                "params_sha256": sha256(params_path), "loader_cfg": lc, "eval": tc, "code_commit": gc.git_commit(),
                "variants": {v: {"steps": list(st), "draws": gc.n_draws(st)} for v, st in V.items()},
                "n_clips": len(rows), "plumbing": plumbing, "trims": trims, "seconds": round(time.time() - t0, 1)}
        (out / f"{stem}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"[gap_score] {name} seed {s}: {len(lg)} inputs scored ({time.time() - t0:.0f}s)", flush=True)
        del model, lg
        pygc.collect()


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=[*gc.SETS, gc.PLUMB])
    ap.add_argument("--seeds", default=",".join(map(str, gc.SEEDS)))
    ap.add_argument("--out", default=str(gc.SCORES))
    ap.add_argument("--params", default=str(gc.PARAMS))
    ap.add_argument("--plumbing", action="store_true")
    a = ap.parse_args(argv)
    seeds = [int(x) for x in a.seeds.split(",")]
    if any(s not in gc.SEEDS for s in seeds):
        raise SystemExit(f"seeds must be among {gc.SEEDS}")
    score(a.set, seeds, Path(a.out), Path(a.params), a.plumbing)


if __name__ == "__main__":
    main()
