r"""Make the check sheet for the draft glosses of the psl.org.pk sentences (one row per sentence).

    .venv\Scripts\python -I scripts\analysis\fesf_gloss_check_sheet.py <order check csv> <out csv>

Columns: id, page (to watch the video), English, Roman Urdu, draft gloss, what the model's order test says, and
two empty columns for the person who checks ("correct signs in order", "note").
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
draft = {}
for line in open(ROOT / "data/manifests/fesf_sentence_gloss_draft_v1.tsv", encoding="utf-8"):
    if line.startswith("#") or "\t" not in line:
        continue
    cid, gl = line.rstrip("\r\n").split("\t")
    draft[cid] = gl
man = {}
for line in open(ROOT / "data/raw/fesf_sentences/manifest.jsonl", encoding="utf-8"):
    m = json.loads(line)
    man.setdefault(str(m["concept_id"]), m)
chk = {}
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")):
    chk.setdefault(r["id"], []).append(r)
rows = []
for cid in sorted(draft, key=int):
    m = man[cid]
    reps = chk.get(cid, [])
    scored = [r for r in reps if r["rank_of_draft_order"]]
    if not scored:
        says = "not tested (one sign, or a sign missing from the sign list)"
    elif all(r["rank_of_draft_order"] == "1" for r in scored):
        says = "model agrees with the draft order in both repetitions" if len(scored) == 2 else "model agrees (one repetition)"
    elif len(scored) == 2 and scored[0]["model_best_order"] == scored[1]["model_best_order"]:
        says = "model prefers another order in both repetitions: " + scored[0]["model_best_order"]
    else:
        says = "model unsure: " + " // ".join(r["model_best_order"] for r in scored)
    missing = [t.strip().lstrip("?~") for t in draft[cid].split(";") if t.strip().lstrip("?").startswith("~")]
    rows.append([cid, m["page"], m["english"], m["roman_urdu"], draft[cid], "; ".join(missing), says, "", ""])
with open(sys.argv[2], "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["id", "video page", "English", "Roman Urdu", "draft signs in order (? = maybe, ~ = no entry in our sign list)",
                "signs missing from our list", "model's order test", "CORRECT signs in order (fill in)", "note"])
    w.writerows(rows)
c = {}
for r in rows:
    k = r[6].split(":")[0]
    c[k] = c.get(k, 0) + 1
print(len(rows), "sentences;", c)
