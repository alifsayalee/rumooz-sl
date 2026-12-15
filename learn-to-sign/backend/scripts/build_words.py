r"""Build learn-to-sign/content/words.csv: every HFAD reference video, linked to the recogniser label it teaches.

    python learn-to-sign/backend/scripts/build_words.py

Reads only files that are in git (sign-to-text):
    data/manifests/psl_word_table.csv        one row per sign video source (HFAD rows: source == "hfad")
    configs/psl_sent/d_vocab.json            the 6,420 labels the word model outputs, in model order
    results/psl_sent/word_signer_counts.csv  how many different people signed each label in the training data
    configs/demo/words81.json                the 79 everyday labels Ali tested on 8 people the model never saw

How an HFAD video is linked to a model label (checked against the label list: 766 of 788 videos link):
    1. the HFAD row's strong match in the psl.org.pk dictionary, if that entry's label is a model label
       (HFAD "mother" -> dictionary "mother": one sign, one label);
    2. otherwise the HFAD row's lemma, if it is a model label (HFAD-only signs such as "weak").
    The 22 that do not link are 13 short sentences, 8 names and "me".
Several HFAD videos can share one label: the Urdu verb forms aao / aaein / aaun are all "come".

Nothing in words.csv says a word is ready to teach. That is decided by measurement (content/tested.csv).
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
S2T = HERE.parents[2] / "sign-to-text"
WORD_TABLE = S2T / "data" / "manifests" / "psl_word_table.csv"
VOCAB = S2T / "configs" / "psl_sent" / "d_vocab.json"
PEOPLE = S2T / "results" / "psl_sent" / "word_signer_counts.csv"
UNSEEN_TEST = S2T / "configs" / "demo" / "words81.json"
OUT = HERE.parents[1] / "content" / "words.csv"

COLUMNS = ["gloss", "video", "word", "meanings", "urdu", "roman_urdu", "kind", "pos", "model_label",
           "people_in_training", "in_unseen_people_test", "videos_for_label"]


def read_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def first(s: str) -> str:
    return s.split("|")[0].strip()


def first_urdu(s: str) -> str:
    """First Urdu form without the source's sense note: 'کیا(سوال)' -> 'کیا'."""
    return re.sub(r"\(.*?\)", "", first(s)).strip()


def model_label(row: dict, by_id: dict[str, dict], labels: set[str]) -> str:
    match = by_id.get(row["strong_match"])
    if match and match["norm_label"] in labels:
        return match["norm_label"]
    return row["lemma"] if row["lemma"] in labels else ""


def build() -> list[dict]:
    table = read_csv(WORD_TABLE)
    by_id = {r["sign_id"]: r for r in table}
    labels = set(json.loads(VOCAB.read_text(encoding="utf-8"))["tokens"])
    people = {r["token"]: r["people"] for r in read_csv(PEOPLE)}
    unseen = set(json.loads(UNSEEN_TEST.read_text(encoding="utf-8")))
    rows = []
    for r in table:
        if r["source"] != "hfad":
            continue
        gloss = r["sign_id"].split(":", 1)[1]
        label = model_label(r, by_id, labels)
        match = by_id.get(r["strong_match"], {})
        rows.append({
            "gloss": gloss,
            "video": f"pk-hfad-1_{gloss}.mp4",
            "word": r["lemma"] or gloss,
            "meanings": r["english"],
            "urdu": first_urdu(r["urdu"]),
            "roman_urdu": match.get("roman_urdu", "").strip().rstrip("."),
            "kind": r["kind"],
            "pos": r["pos"],
            "model_label": label,
            "people_in_training": people.get(label, "") if label else "",
            "in_unseen_people_test": int(label in unseen) if label else 0,
        })
    shared = Counter(r["model_label"] for r in rows if r["model_label"])
    for r in rows:
        r["videos_for_label"] = shared.get(r["model_label"], 0)
    return sorted(rows, key=lambda r: r["gloss"])


def main() -> int:
    rows = build()
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    linked = sum(1 for r in rows if r["model_label"])
    unseen = sum(1 for r in rows if r["in_unseen_people_test"])
    print(f"{OUT.name}: {len(rows)} HFAD videos, {linked} linked to a model label, "
          f"{unseen} of them in the 8-unseen-people test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
