r"""Check the draft glosses of the psl.org.pk sentences and test their ORDER against the videos with a model.

    .venv\Scripts\python -I scripts\analysis\fesf_gloss_draft_check.py --model <run folder> [--out <csv>]

Part 1 (no model): every sentence of the manifest has one draft line; every sign that is not marked "~" is an
entry of the model's sign list.

Part 2 (model, report only): for each of the two repetitions of a sentence, the model scores (CTC likelihood)
every order of the draft's known signs, with and without the optional ones ("?"). Reported: how often the
draft's order is the best one, how often the two repetitions agree on the best order, and what plain guessing
would give. This does NOT make the draft a transcription; it says whether the model can tell orders apart at all
and where it disagrees with the draft.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DRAFT = ROOT / "data/manifests/fesf_sentence_gloss_draft_v1.tsv"
MANIFEST = ROOT / "data/raw/fesf_sentences/manifest.jsonl"
PACK = ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
MAX_PERM = 5            # orders are tried for up to 5 known signs (120 orders)


def read_draft():
    out = {}
    for line in open(DRAFT, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        cid, gl = line.rstrip("\n").split("\t")
        assert cid not in out, cid
        out[cid] = [t.strip() for t in gl.split(";") if t.strip()]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    draft = read_draft()
    man = {}
    for line in open(MANIFEST, encoding="utf-8"):
        m = json.loads(line)
        man.setdefault(str(m["concept_id"]), m)
    missing = sorted(set(man) - set(draft))
    extra = sorted(set(draft) - set(man))
    print(f"sentences in the manifest {len(man)} | draft lines {len(draft)} | without a draft {missing} | unknown ids {extra}")

    import numpy as np
    import torch
    from rumooz_ml.psl_sent.features import to_features
    from rumooz_ml.psl_sent.model import SignCTC, greedy_decode
    from rumooz_ml.psl_sent.pack import PointsPack, prepare

    p = Path(a.model)
    d = torch.load(p / "model.pt" if p.is_dir() else p, map_location="cpu", weights_only=True)
    model = SignCTC(**d["model_kwargs"])
    model.load_state_dict(d["state_dict"])
    model.eval()
    tokens = list(d["tokens"])
    idx = {t: i + 1 for i, t in enumerate(tokens)}          # 0 = blank

    bad = sorted({t.lstrip("?") for g in draft.values() for t in g
                  if not t.lstrip("?").startswith("~") and t.lstrip("?") not in idx})
    print("signs written as known but not in the sign list:", bad)
    n_full = sum(all(not t.lstrip("?").startswith("~") for t in g) for g in draft.values())
    n_unknown = len({t.lstrip("?") for g in draft.values() for t in g if t.lstrip("?").startswith("~")})
    n_signs = sum(len([t for t in g if not t.startswith("?")]) for g in draft.values())
    print(f"sentences whose draft has only known signs: {n_full} of {len(draft)} | different missing signs: {n_unknown} "
          f"| signs in all drafts (without the optional ones): {n_signs}")
    lens = sorted({len([t for t in g if not t.startswith('?')]) for g in draft.values()})
    print("draft lengths:", {k: sum(len([t for t in g if not t.startswith('?')]) == k for g in draft.values()) for k in lens})
    if bad:
        return 1

    pack = PointsPack(str(PACK))
    keys = pack.keys
    fesf = sorted(k for k in keys if k.startswith("fesf/"))
    by_id = {}
    for k in fesf:
        cid = k.split("/")[1].split("-")[0]
        by_id.setdefault(cid, []).append(k)
    print(f"sentence clips in the pack: {len(fesf)} of {len(by_id)} sentences")

    def score(logp, seq):
        if not seq:
            return float(logp[:, 0].sum())
        tgt = torch.tensor([seq])
        loss = torch.nn.functional.ctc_loss(logp[:, None, :], tgt, torch.tensor([logp.shape[0]]),
                                            torch.tensor([len(seq)]), blank=0, reduction="sum", zero_infinity=False)
        return -float(loss)

    rows = []
    with torch.no_grad():
        for cid, ks in sorted(by_id.items()):
            g = draft.get(cid)
            if g is None:
                continue
            known = [t for t in g if not t.lstrip("?").startswith("~")]
            must = [idx[t] for t in known if not t.startswith("?")]
            opt = [idx[t.lstrip("?")] for t in known if t.startswith("?")]
            draft_seq = tuple(idx[t.lstrip("?")] for t in known)       # draft order with the optional signs
            draft_must = tuple(must)
            per_rep = []
            for k in sorted(ks):
                feats = to_features(prepare(pack.raw(k)).seq)
                logits, ol = model(torch.from_numpy(feats)[None], torch.tensor([len(feats)]))
                logp = torch.log_softmax(logits[0, : int(ol[0])], dim=-1)
                free = [tokens[j - 1] for j in greedy_decode(logits, ol)[0]]
                best = None
                if 2 <= len(must) <= MAX_PERM and len(set(must)) == len(must):
                    cands = {}
                    for perm in itertools.permutations(must):
                        cands[perm] = score(logp, list(perm))
                    best = max(cands, key=cands.get)
                    rank = 1 + sum(v > cands[draft_must] for v in cands.values())
                    n_orders = len(cands)
                else:
                    rank = n_orders = None
                with_opt = score(logp, list(draft_seq)) if opt else None
                without = score(logp, list(draft_must)) if must else None
                per_rep.append(dict(key=k, frames=len(feats), free=free, best=best, rank=rank, n_orders=n_orders,
                                    with_opt=with_opt, without=without))
            rows.append(dict(cid=cid, draft=g, must=draft_must, reps=per_rep))

    # ---- report
    scored = [(r, rep) for r in rows for rep in r["reps"] if rep["rank"] is not None]
    top = sum(rep["rank"] == 1 for _, rep in scored)
    chance = sum(1 / rep["n_orders"] for _, rep in scored)
    print(f"\nORDER: clips with 2 to {MAX_PERM} different known signs: {len(scored)} | the draft's order is the model's best "
          f"order in {top} ({100 * top / max(len(scored), 1):.1f}%) | plain guessing would give {chance:.1f} "
          f"({100 * chance / max(len(scored), 1):.1f}%)")
    by_n = {}
    for r, rep in scored:
        b = by_n.setdefault(len(r["must"]), [0, 0])
        b[1] += 1
        b[0] += rep["rank"] == 1
    print("  by number of signs (draft order best / clips):", {k: f"{a}/{b}" for k, (a, b) in sorted(by_n.items())})
    pairs = [r for r in rows if len(r["reps"]) == 2 and all(rep["best"] is not None for rep in r["reps"])]
    agree = sum(r["reps"][0]["best"] == r["reps"][1]["best"] for r in pairs)
    both = sum(r["reps"][0]["best"] == r["reps"][1]["best"] == r["must"] for r in pairs)
    ch2 = sum(1 / r["reps"][0]["n_orders"] for r in pairs)
    print(f"  sentences with two scored repetitions: {len(pairs)} | both repetitions choose the same order: {agree} "
          f"(guessing: {ch2:.1f}) | same order AND the draft's: {both}")
    optc = [(rep["with_opt"], rep["without"]) for r in rows for rep in r["reps"]
            if rep["with_opt"] is not None and rep["without"] is not None]
    print(f"  optional signs: in {sum(w > wo for w, wo in optc)} of {len(optc)} clips the model prefers the draft WITH them")
    known_sets = [(set(tokens[i - 1] for i in r["must"]), set(rep["free"])) for r in rows for rep in r["reps"] if r["must"]]
    hit = sum(len(a & b) for a, b in known_sets)
    tot = sum(len(a) for a, b in known_sets)
    print(f"  free reading: {hit} of {tot} draft signs appear in the model's own answer ({100 * hit / max(tot, 1):.1f}%)")
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "clip", "frames", "draft", "model_best_order", "rank_of_draft_order", "orders_tried", "model_free_answer"])
            for r in rows:
                for rep in r["reps"]:
                    w.writerow([r["cid"], rep["key"], rep["frames"], " | ".join(r["draft"]),
                                " | ".join(tokens[i - 1] for i in rep["best"]) if rep["best"] else "",
                                rep["rank"] or "", rep["n_orders"] or "", " | ".join(rep["free"])])
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
