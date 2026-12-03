r"""Stage B, a look after the results (NOT a planned test): how well do the saved models read STITCHED sentences?

    .venv\Scripts\python -I scripts\analysis\psl_sent_b_stitched_test.py --runs <runs folder> [--n 300]

Two stitched tests, no augmentation and no speed change, joined exactly like training examples (tight cuts,
in-between frames):
  A  written sentences the model did not train on (from the pool of seed 1, minus every sentence of the pool of
     seed 0), stitched from clips that WERE in training. New sentence, known clips.
  B  random-order sequences of 2 to 5 of the 300 test-5 words, stitched from their second repetitions, which
     were kept out of every run. Known words, clips never seen, same signer.
Only models trained with seed 0 are read (they used the pool of seed 0).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from b_predict import load_model  # noqa: E402
from rumooz_ml.psl_sent.b_data import WHOLE_VIDEO_FLAGS, pack_columns  # noqa: E402
from rumooz_ml.psl_sent.compose import compose  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.model import greedy_decode  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.tight import tight_cut_raw  # noqa: E402

PACK = ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"


def edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[len(b)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--models", default="B0_seed0,B1_R1_seed0")
    a = ap.parse_args()
    cols = pack_columns(PACK)
    pack = PointsPack(str(PACK))
    t5 = json.loads((ROOT / "configs/psl_sent/b_folds/b_test5.json").read_text(encoding="utf-8"))
    held = {i["clip_id"] for i in t5["items"]}
    by_lemma: dict[str, list[str]] = {}
    for k, s, lem, fl in zip(cols["key"], cols["source"], cols["lemma"], cols["flags"]):
        k, s, lem = str(k), str(s), str(lem)
        if s not in ("dict", "hfad") or k in held:
            continue
        if {f.split(":")[0] for f in str(fl).split(";") if f} & set(WHOLE_VIDEO_FLAGS):
            continue
        by_lemma.setdefault(lem, []).append(k)
    cache: dict[str, tuple] = {}

    def clip(k):
        if k not in cache:
            raw = pack.raw(k)
            c = prepare(raw)
            tc = tight_cut_raw(raw)
            cache[k] = (c, None if tc.fallback else (c.prepared.to25(tc.start), c.prepared.to25(tc.end)))
        return cache[k]

    def stitch(keys):
        cl = [clip(k) for k in keys]
        tight = {c.key: t for c, t in cl}
        return to_features(compose([c for c, _ in cl], "tight_smooth", None, tight=tight))

    def pool(seed):
        with gzip.open(ROOT / f"configs/psl_sent/b_pools/b_pool_seed{seed}.json.gz", "rt", encoding="utf-8") as f:
            return [tuple(s) for s in json.load(f)["sentences"]]

    rng = np.random.default_rng(20261203)
    p0 = set(pool(0))
    cand = [s for s in dict.fromkeys(pool(1)) if s not in p0 and len(s) >= 2 and all(t in by_lemma for t in s)]
    test_a = []
    for i in rng.permutation(len(cand))[: a.n]:
        s = cand[int(i)]
        test_a.append((list(s), [by_lemma[t][int(rng.integers(len(by_lemma[t])))] for t in s]))
    items = t5["items"]
    test_b = []
    for _ in range(a.n):
        idx = rng.choice(len(items), size=int(rng.integers(2, 6)), replace=False)
        test_b.append(([items[int(j)]["lemma"] for j in idx], [items[int(j)]["clip_id"] for j in idx]))
    print(f"test A: {len(test_a)} new written sentences from {len(cand)} candidates, stitched from training clips")
    print(f"test B: {len(test_b)} random sequences of 2 to 5 test-5 words, stitched from held-out second repetitions")
    feats = {"A": [(ref, stitch(keys)) for ref, keys in test_a], "B": [(ref, stitch(keys)) for ref, keys in test_b]}
    for name in feats:
        L = [len(f) for _, f in feats[name]]
        print(f"  {name}: frames min / median / max {min(L)} / {int(np.median(L))} / {max(L)}; signs per sentence "
              f"{np.mean([len(r) for r, _ in feats[name]]):.1f} on average")
    for m in a.models.split(","):
        model, tokens, settings = load_model(Path(a.runs) / m)
        assert settings.get("seed") == 0, "only seed-0 models (pool of seed 0)"
        for name in ("A", "B"):
            err = n = exact = empty = 0
            shown = []
            with torch.no_grad():
                for ref, f in feats[name]:
                    if len(f) > 600:
                        continue
                    logits, ol = model(torch.from_numpy(f)[None], torch.tensor([len(f)]))
                    hyp = [tokens[j - 1] for j in greedy_decode(logits, ol)[0]]
                    err += edit(ref, hyp)
                    n += len(ref)
                    exact += hyp == ref
                    empty += not hyp
                    if len(shown) < 4:
                        shown.append((" | ".join(ref), " | ".join(hyp) or "(nothing)"))
            k = len(feats[name])
            print(f"{m} test {name}: WER {100 * err / n:.1f}% ({err} errors in {n} signs); sentences exactly right "
                  f"{exact} of {k} = {100 * exact / k:.1f}%; no answer {empty}")
            for r, h in shown:
                print(f"      ref: {r}\n      hyp: {h}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
