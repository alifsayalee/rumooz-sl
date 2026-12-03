r"""Stage C, step 1: where does each word sit inside a real sentence clip?

    .venv\Scripts\python -I scripts\psl_sent\c_align.py --runs <stage B runs folder>

CSLRPSL2024 has one label per sentence and no word times. A stage-B model that was TRAINED on a sentence reads it
(91 to 95 % of unseen clips exactly), so its outputs are lined up with the known label (the best CTC path that
spells the label, "forced alignment"). Each word gets the output step(s) where the model says it; the cut
between two words is put half-way between them; the first word starts at the clip's signing start and the last
ends at its signing end.

For each held-out set (R1, R2, R3) the model of that set (B1_<set>_seed0) lines up the clips of ITS 11 training
sentences only, so nothing of a held-out sentence is touched:
  split "train": the clips the model trained on           -> words for training examples
  split "test2": the 20 % kept out of training (test 2)   -> words for a test of new combinations only
Writes data/manifests/psl_c_segments_<set>.csv (frames are 25 fps frames of the prepared clip, both included).
A clip is marked usable only when the model, reading freely, gives exactly the label.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from b_predict import load_model  # noqa: E402
from rumooz_ml.psl_sent.b_data import pack_columns, read_cslr, read_folds  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.model import greedy_decode  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402

PACK = ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
STRIDE = 2


def forced_path(logp: np.ndarray, label: list[int]) -> tuple[list[tuple[int, int]], float] | None:
    """Best CTC path that spells `label`. logp (T, V) log-probabilities, blank = 0.
    -> per label token its (first, last) output step, and the path's log-probability; None when T is too short."""
    ext = [0]
    for t in label:
        ext += [t, 0]
    s, t_n = len(ext), logp.shape[0]
    neg = -1e30
    d = np.full((t_n, s), neg)
    back = np.zeros((t_n, s), dtype=np.int8)
    d[0, 0] = logp[0, 0]
    if s > 1:
        d[0, 1] = logp[0, ext[1]]
    for t in range(1, t_n):
        for j in range(s):
            best, arg = d[t - 1, j], 0
            if j >= 1 and d[t - 1, j - 1] > best:
                best, arg = d[t - 1, j - 1], 1
            if j >= 2 and ext[j] != 0 and ext[j] != ext[j - 2] and d[t - 1, j - 2] > best:
                best, arg = d[t - 1, j - 2], 2
            if best > neg / 2:
                d[t, j] = best + logp[t, ext[j]]
                back[t, j] = arg
    j = s - 1 if (s == 1 or d[t_n - 1, s - 1] >= d[t_n - 1, s - 2]) else s - 2
    if d[t_n - 1, j] < neg / 2:
        return None
    score = float(d[t_n - 1, j])
    states = [0] * t_n
    for t in range(t_n - 1, -1, -1):
        states[t] = j
        j -= int(back[t, j])
    spans = []
    for k in range(len(label)):
        fr = [t for t, st in enumerate(states) if st == 2 * k + 1]
        if not fr:
            return None
        spans.append((fr[0], fr[-1]))
    return spans, score


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--sets", default="R1,R2,R3")
    a = ap.parse_args()
    cs = read_cslr(ROOT)
    sets, t2, _ = read_folds(ROOT / "configs/psl_sent/b_folds")
    cols = pack_columns(PACK)
    pack = PointsPack(str(PACK))
    by_sent: dict[int, list[str]] = {}
    for k, s, g in zip(cols["key"], cols["source"], cols["group"]):
        if str(s) == "cslr":
            by_sent.setdefault(int(str(g).split(":")[1]), []).append(str(k))
    for rset in a.sets.split(","):
        model, tokens, settings = load_model(Path(a.runs) / f"B1_{rset}_seed0")
        assert settings.get("set") == rset and settings.get("arm") == "B1"
        tidx = {t: i + 1 for i, t in enumerate(tokens)}
        train = sets["sets"][rset]["training"]
        rows, stat = [], {"train": [0, 0], "test2": [0, 0]}
        with torch.no_grad():
            for no in train:
                label = list(cs[no].tokens)
                ids = [tidx[t] for t in label]
                kept = set(t2["clips"][str(no)])
                for k in by_sent[no]:
                    split = "test2" if k in kept else "train"
                    c = prepare(pack.raw(k))
                    feats = to_features(c.seq)
                    logits, ol = model(torch.from_numpy(feats)[None], torch.tensor([len(feats)]))
                    lp = torch.log_softmax(logits[0, : int(ol[0])], -1).numpy()
                    hyp = [tokens[i - 1] for i in greedy_decode(logits, ol)[0]]
                    ok = hyp == label
                    stat[split][0] += 1
                    stat[split][1] += ok
                    res = forced_path(lp, ids)
                    if res is None:
                        continue
                    spans, score = res
                    n = len(c.seq)
                    lo = c.cut_start if c.cut_ok else 0
                    hi = c.cut_end if c.cut_ok else n - 1
                    first, last = STRIDE * spans[0][0], min(n - 1, STRIDE * spans[-1][1] + 1)
                    lo, hi = min(lo, first), max(hi, last)
                    cuts = [lo]
                    for i in range(len(spans) - 1):
                        cuts.append(int(round((STRIDE * spans[i][1] + STRIDE * spans[i + 1][0]) / 2.0)) + 1)
                    cuts.append(hi + 1)
                    for i, tok in enumerate(label):
                        s0, s1 = cuts[i], cuts[i + 1] - 1
                        conf = float(np.exp(lp[spans[i][0]: spans[i][1] + 1, ids[i]]).max())
                        rows.append({"set": rset, "clip_id": k, "sentence": no, "split": split, "pos": i,
                                     "n_tokens": len(label), "lemma": tok, "start": s0, "end": s1,
                                     "spike_first": STRIDE * spans[i][0], "spike_last": STRIDE * spans[i][1],
                                     "conf": round(conf, 4), "greedy_ok": int(ok), "n_frames": n,
                                     "cut_start": c.cut_start, "cut_end": c.cut_end, "cut_ok": int(c.cut_ok),
                                     "path_logp": round(score, 3)})
        out = ROOT / f"data/manifests/psl_c_segments_{rset}.csv"
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        use = [r for r in rows if r["greedy_ok"] and r["end"] - r["start"] + 1 >= 4]
        lens = np.array([r["end"] - r["start"] + 1 for r in use])
        words = sorted({r["lemma"] for r in use if r["split"] == "train"})
        print(f"{rset}: clips read exactly, train {stat['train'][1]} of {stat['train'][0]}, test2 {stat['test2'][1]} of "
              f"{stat['test2'][0]}; word pieces {len(rows)}, usable {len(use)} (train {sum(r['split'] == 'train' for r in use)},"
              f" test2 {sum(r['split'] == 'test2' for r in use)}); length in frames min / median / max "
              f"{lens.min()} / {int(np.median(lens))} / {lens.max()}; conf median {np.median([r['conf'] for r in use]):.3f}")
        print(f"   {len(words)} real words: {json.dumps(words)}")
        print(f"   wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
