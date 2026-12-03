r"""Clean the on-screen sentences read by onscreen_text_ocr.py and join neighbours with the same text.

Drops the editor's watermark and other marks, tokens that are misread Urdu script (all capitals, digits mixed
with letters, lone letters), and the channel title. Writes <ocr dir>/_sentences_clean.csv
(video, k, start_s, end_s, seconds, n_words, text, raw).

    .venv\Scripts\python -I scripts\analysis\onscreen_text_clean.py data\raw\humair_irfan\_ocr
"""
import collections
import csv
import random
import re
import statistics as st
import sys
from pathlib import Path

MARKS = {"kinemaster", "vocabineer", "kin", "ocu", "psl", "subscribe", "subscribed", "share", "like"}
KEEP_CAPS = {"TV", "OK", "AC", "ATM", "DVD", "USA", "UK", "CNIC", "SIM", "PIN", "ID", "AM", "PM"}
TITLE = re.compile(r"^(p?akistan )?s?ign language$", re.I)


def clean(text: str) -> str:
    out = []
    for tok in text.split():
        core = tok.strip(".,?!'\"-")
        if not core:
            continue
        low = core.lower()
        if low in MARKS:
            continue
        if re.search(r"\d", core) and re.search(r"[A-Za-z]", core):
            continue
        if re.fullmatch(r"[\d.,]+", core):
            out.append(tok)
            continue
        if not re.fullmatch(r"[A-Za-z']+", core):
            continue
        if len(core) == 1 and core not in ("I", "a", "A"):
            continue
        if len(core) >= 2 and core.isupper() and core not in KEEP_CAPS:
            continue
        if re.search(r"[a-z][A-Z]", core):          # "OuS", "JIl": misread script
            continue
        out.append(tok)
    s = " ".join(out).strip(" -,")
    return "" if TITLE.match(s.strip(" ?.!")) else s


def main():
    d = Path(sys.argv[1])
    rows = []
    for f in sorted(d.glob("*_ocr.csv")):
        rows += list(csv.DictReader(open(f, encoding="utf-8")))
    kept = []
    for r in rows:
        t = clean(r["text"])
        words = re.findall(r"[A-Za-z']{2,}|\bI\b|\ba\b", t)
        if not t or not any(len(w) >= 3 for w in words):
            continue
        a, b = float(r["start_s"]), float(r["end_s"])
        if kept and kept[-1]["video"] == r["video"] and kept[-1]["text"].lower().strip(" ?.!") == t.lower().strip(" ?.!") \
                and a - kept[-1]["end_s"] <= 2.0:
            kept[-1]["end_s"] = b
            continue
        kept.append({"video": r["video"], "start_s": a, "end_s": b, "text": t, "raw": r["text"], "n_words": len(words)})
    per = collections.Counter()
    with open(d / "_sentences_clean.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "k", "start_s", "end_s", "seconds", "n_words", "text", "raw"])
        for r in kept:
            w.writerow([r["video"], per[r["video"]], f"{r['start_s']:.2f}", f"{r['end_s']:.2f}",
                        f"{r['end_s'] - r['start_s']:.2f}", r["n_words"], r["text"], r["raw"]])
            per[r["video"]] += 1
    dur = [r["end_s"] - r["start_s"] for r in kept]
    texts = collections.Counter(r["text"].lower().strip(" ?.!") for r in kept)
    sent = [r for r in kept if r["n_words"] >= 2]
    print(f"raw segments {len(rows)} | kept {len(kept)} in {len(per)} of {len(list(d.glob('*_ocr.csv')))} videos | "
          f"with 2 or more words {len(sent)} | one word {len(kept) - len(sent)} | distinct texts {len(texts)} "
          f"(2+ words: {len({r['text'].lower().strip(' ?.!') for r in sent})}) | hours on screen {sum(dur) / 3600:.2f}")
    print(f"seconds: median {st.median(dur):.1f} | under 2 s {sum(x < 2 for x in dur)} | 2 to 8 s {sum(2 <= x < 8 for x in dur)}"
          f" | 8 to 20 s {sum(8 <= x < 20 for x in dur)} | over 20 s {sum(x >= 20 for x in dur)}")
    print("words per text:", sorted(collections.Counter(min(r["n_words"], 10) for r in kept).items()))
    vocab = collections.Counter(w.lower() for r in sent for w in re.findall(r"[A-Za-z']+", r["text"]))
    print("distinct words in 2+ word texts:", len(vocab), "| top 50:", " ".join(w for w, _ in vocab.most_common(50)))
    random.seed(3)
    for r in random.sample(kept, 40):
        print(f"   {r['video']} {r['start_s']:7.1f} {r['end_s'] - r['start_s']:5.1f}s | {r['text']}   <<< {r['raw']}")


if __name__ == "__main__":
    main()
