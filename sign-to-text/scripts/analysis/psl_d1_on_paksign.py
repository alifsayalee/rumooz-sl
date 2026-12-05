r"""The 6,420-sign model D1_ALL_seed0_8N, as it is, on the PakSign clips (5 signers it never saw; no training here).

    .venv\Scripts\python -I scripts\analysis\psl_d1_on_paksign.py

Every PakSign clip whose word is a sign of the sign list is read as ONE sign: the answer is the sign with the highest
one-sign CTC score among all 6,420 (open), and among the PakSign words of the list only (closed). Reported by signer and
by how many people of OUR data signed the word (results/psl_sent/word_signer_counts.csv minus the PakSign signers).
"""
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.k_data import one_sign_scores  # noqa: E402
from rumooz_ml.psl_sent.model import SignCTC  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402

torch.set_num_threads(2)
MODEL = ROOT / "results/kaggle_alifsayali_rumooz-psl-sent-d/psl_sent_d_runs/D1_ALL_seed0_8N/model.pt"
d = torch.load(MODEL, map_location="cpu", weights_only=True)
tokens = list(d["tokens"])
kw = {k: v for k, v in d["model_kwargs"].items() if k != "n_signs"}
model = SignCTC(len(tokens), **kw)
model.load_state_dict(d["state_dict"], strict=True)
model.eval()
idx = {t: i for i, t in enumerate(tokens)}

sp = json.load(open(ROOT / "configs/psl_sent/k_splits.json", encoding="utf-8"))
people = {}
with open(ROOT / "results/psl_sent/word_signer_counts.csv", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        n = int(r["people"]) - (5 if "paksign" in r["sources"].split("+") else 0)
        people[r["token"]] = (n, r["sources"])
ids = [k for k, c in sp["clips"].items() if c["token"] in idx]
words = sorted({sp["clips"][k]["token"] for k in ids})
closed = [idx[w] for w in words]
print(f"model {d['settings'].get('name')} with {len(tokens)} signs; PakSign clips of words in the sign list: {len(ids)} "
      f"of {len(sp['clips'])}; words {len(words)}")

pack = PointsPack(ROOT / "kaggle_upload/psl_sent_k/psl_sent_k_points_v1.npz")
rows = []
with torch.no_grad():
    for n, k in enumerate(ids):
        c = sp["clips"][k]
        feats = to_features(prepare(pack.raw(k)).seq)
        x = torch.from_numpy(np.ascontiguousarray(feats))[None]
        logits, ol = model(x, torch.tensor([len(feats)]))
        logp = logits[0, :int(ol[0])].float().log_softmax(-1).numpy()
        sc = one_sign_scores(logp)
        order = np.argsort(-sc, kind="stable")
        ref = idx[c["token"]]
        rank = int(np.where(order == ref)[0][0]) + 1
        cl = max(closed, key=lambda j: (sc[j], -j))
        rows.append({"id": k, "signer": c["signer"], "ref": c["token"], "top1": tokens[int(order[0])], "rank": rank,
                     "closed_top1": tokens[cl], "people": people[c["token"]][0]})
        if (n + 1) % 200 == 0:
            print(f"  {n + 1} clips", flush=True)


def line(name, rs):
    n = len(rs)
    t1 = sum(r["rank"] == 1 for r in rs)
    t5 = sum(r["rank"] <= 5 for r in rs)
    cc = sum(r["closed_top1"] == r["ref"] for r in rs)
    print(f"  {name:<28} clips {n:5d} | among 6,420: top-1 {t1:4d} = {100 * t1 / n:5.1f} %, top-5 {t5:4d} = "
          f"{100 * t5 / n:5.1f} % | among the {len(words)} PakSign words: {cc:4d} = {100 * cc / n:5.1f} %")


print("\nall clips")
line("all", rows)
print("by signer")
for s in sorted({r["signer"] for r in rows}):
    line(s, [r for r in rows if r["signer"] == s])
print("by how many people of our data signed the word (without PakSign)")
for lo, hi, name in ((1, 1, "1 person"), (2, 3, "2-3 people"), (4, 4, "4 people"), (5, 99, "5 or more")):
    rs = [r for r in rows if lo <= r["people"] <= hi]
    if rs:
        line(f"{name} ({len({r['ref'] for r in rs})} words)", rs)
print("\nwords and their people:", {w: people[w][0] for w in words})
miss = collections.Counter(r["top1"] for r in rows if r["rank"] != 1).most_common(8)
print("most frequent wrong answers:", miss)
out = ROOT / "results/psl_sent/d1_on_paksign.jsonl"
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("wrote", out)
