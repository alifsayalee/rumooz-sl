"""M2: match the 100 selected psl.org.pk words to HFAD clips -> configs/test_pairs_100.csv (run in .venv).

Sources: configs/match_table_psl_hfad_signspeak.csv (776-set labels, strong and weak-synonym columns)
and filename matching against data/manifests/hfad_index.csv. Paths are relative to the repo root.
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = ROOT / "data"
rd = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf-8")))
sel = rd(ROOT / "configs/selected_100.csv")
mt = {r["word_id"]: r for r in rd(ROOT / "configs/match_table_psl_hfad_signspeak.csv")}
psl = {r["word_id"]: r for r in rd(data / "manifests/psl_dictionary_index.csv")}
hf = {r["gloss"]: r for r in rd(data / "manifests/hfad_index.csv")}


def norm(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


hf_norm = {}
for g in hf:
    hf_norm.setdefault(norm(re.sub(r"\(.*?\)", "", g)), []).append(g)

out = []
for r in sel:
    wid = r["word_id"]
    m = mt.get(wid, {})
    strong = [x.strip()[len("pk-hfad-1_"):] for x in (m.get("hfad776_strong_label") or "").split(";") if x.strip()]
    weak = [x.strip()[len("pk-hfad-1_"):] for x in (m.get("hfad776_weak_synonym_label") or "").split(";") if x.strip()]
    cands = [(g, "strong") for g in strong] + [(g, "weak") for g in weak]
    chosen, mtype = None, "none"
    for g, t in cands:
        if g in hf:
            chosen, mtype = g, t
            break
    if not chosen:  # filename matching
        for g in hf_norm.get(norm(r["english_label"]), []):
            chosen, mtype = g, "filename"
            break
    present = [g for g, _ in cands if g in hf]
    p = psl.get(wid, {})
    out.append({"word_id": wid, "english_label": r["english_label"], "psl_path": ("data/" + p["local_path"]) if p.get("local_path") else "",
                "hfad_path": hf[chosen]["path"].join(["data/", ""]) if chosen else "", "match_type": mtype,
                "hfad_gloss": chosen or "", "n_hfad_candidates": len(present), "hfad_candidates": ";".join(present),
                "flag": "" if chosen else "NO_HFAD_CLIP"})
    if chosen and len(present) > 1:
        out[-1]["flag"] = "MULTI_CANDIDATE(first used)"
    if chosen and mtype == "weak":
        out[-1]["flag"] = (out[-1]["flag"] + " WEAK_SYNONYM").strip()
with open(ROOT / "configs/test_pairs_100.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
import collections
print(collections.Counter(o["match_type"] for o in out))
for o in out:
    if o["flag"]:
        print(o["word_id"], o["english_label"], "|", o["hfad_gloss"], "|", o["flag"], "|", o["hfad_candidates"])
