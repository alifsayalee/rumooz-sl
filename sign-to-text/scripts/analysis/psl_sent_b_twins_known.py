"""What do the B1 models say on the psl.org.pk twins of sentences they WERE trained on (other signers)?
argv: root, runs dir. Not a test of the plan; a look after the results (marked as such)."""
import csv
import json
import sys
from pathlib import Path

root, runs = Path(sys.argv[1]), Path(sys.argv[2])
labels = {}
for r in csv.DictReader(open(root / "configs/psl_sent/cslr_glosses.csv", encoding="utf-8-sig")):
    labels[int(r["sentence_no"])] = r["lemmas"]
tw = list(csv.DictReader(open(root / "configs/psl_sent/fesf_cslr_twins.csv", encoding="utf-8-sig")))
print("twin table columns:", list(tw[0].keys()))
sets = json.loads((root / "configs/psl_sent/b_folds/b_sets.json").read_text(encoding="utf-8"))["sets"]
used = [r for r in tw if str(r.get("used", "")).strip() in ("1", "True", "true")]
for name, rset in (("B1_R1_seed0", "R1"), ("B1_R1_seed1", "R1"), ("B1_R2_seed0", "R2"), ("B1_R3_seed0", "R3"), ("B0_seed0", None)):
    rows = {r["id"]: r for r in (json.loads(x) for x in open(runs / name / "decoded.jsonl", encoding="utf-8")) if r["test"] == "test3"}
    train = set(sets[rset]["training"]) if rset else set()
    n = ok = 0
    print(f"\n{name}: twins of its TRAINING sentences" if rset else f"\n{name}: all twins (it trained on no real sentence)")
    for t in used:
        cols = list(t.keys())
        no = int(t[cols[0]])
        if rset and no not in train:
            continue
        fid = t[[c for c in cols if "fesf" in c.lower() or "psl" in c.lower()][0]]
        hits = sorted(k for k in rows if k.split("/")[1].split("-")[0] == str(fid).split()[0].split("-")[0])
        for k in hits:
            hyp = " ".join(rows[k]["hyp"]) or "(nothing)"
            n += 1
            ok += hyp == labels[no]
            print(f"   S{no:<2} label: {labels[no]:<40} | {k:<42} -> {hyp}")
    print(f"   output equals the CSLR label: {ok} of {n}")
