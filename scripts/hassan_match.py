r"""Hassan Ahmad videos: final word segments + caption -> word matching (run in .venv).

Inputs
  data/qc/hassan/segments_raw/<video_id>.csv   from scripts/hassan_segment.py (OCR captions)
  configs/hassan_segment_overrides.csv         manual fixes after looking at the contact sheets
  configs/hassan_aliases.csv                   caption -> our label (strong / weak, or blocked)
  configs/test_pairs_100.csv                   our 100 words (english_label)
Outputs
  configs/hassan_segments.csv     every word segment of every video (active_* filled later by
                                  scripts/hassan_clips.py, which runs MediaPipe on the matched ones)
  configs/hassan_test_pairs.csv   one row per matched word of ours (best segment: strong before weak,
                                  then highest OCR confidence); other candidate segments listed

Usage: .venv\Scripts\python scripts\hassan_match.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rumooz_ml.hassan import match_caption, normalize_caption  # noqa: E402

RAW_SEGS = ROOT / "data" / "qc" / "hassan" / "segments_raw"
SEG_CSV = ROOT / "configs" / "hassan_segments.csv"
PAIRS_CSV = ROOT / "configs" / "hassan_test_pairs.csv"
OVERRIDES = ROOT / "configs" / "hassan_segment_overrides.csv"
ALIASES = ROOT / "configs" / "hassan_aliases.csv"
INDEX = ROOT / "data" / "raw" / "hassan" / "hassan_index.csv"

SEG_FIELDS = ["seg_id", "video_id", "topic", "kind", "caption_text", "start_s", "end_s", "active_start_s",
              "active_end_s", "ocr_confidence", "active_method", "source", "note"]
PAIR_FIELDS = ["word_id", "english_label", "hassan_caption", "video_id", "start", "end", "match_quality", "rule",
               "seg_id", "caption_start", "caption_end", "clip_path", "npz_path", "start_frame", "end_frame",
               "other_candidates", "note"]


def read_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]


def load_aliases(p: Path = ALIASES) -> dict[str, tuple[str, str]]:
    return {normalize_caption(r["caption"]): (normalize_caption(r["label"]), r["quality"].strip())
            for r in read_csv(p) if not r["caption"].startswith("#")}


def segment_kind(s: dict, video_dur: float) -> str:
    """word | title (opening title card) | outro (closing logo card, garbled OCR) | other (set by an override)."""
    if s.get("kind"):
        return s["kind"]
    t = normalize_caption(s["caption_text"])
    if t.startswith("pakistan sign language") and float(s["start_s"]) < 3:
        return "title"
    if float(s["start_s"]) > video_dur - 15 and float(s.get("ocr_confidence") or 1) < 0.6:
        return "outro"
    return "word"


def apply_overrides(segs: list[dict], overrides: list[dict]) -> list[dict]:
    """overrides rows: video_id, start_s (of the raw segment, +-0.3 s), action, caption_text,
    new_start_s, new_end_s, note. action: relabel | drop | retime | add | other (not a word)."""
    out = [dict(s) for s in segs]
    for o in overrides:
        act = o["action"].strip()
        if act == "add":
            out.append({"video_id": o["video_id"], "caption_text": o["caption_text"],
                        "start_s": float(o["new_start_s"]), "end_s": float(o["new_end_s"]),
                        "ocr_confidence": "", "source": "manual", "note": o.get("note", "")})
            continue
        t = float(o["start_s"])
        hit = [s for s in out if s["video_id"] == o["video_id"] and abs(float(s["start_s"]) - t) <= 0.3]
        if len(hit) != 1:
            raise SystemExit(f"override {o} matches {len(hit)} segments")
        s = hit[0]
        if act == "drop":
            out.remove(s)
            continue
        if act == "other":  # a caption that is not a word (e.g. "and so on....")
            s["kind"] = "other"
            s["note"] = o.get("note", "")
            continue
        if act == "relabel":
            s["caption_text"] = o["caption_text"]
        elif act == "retime":
            if o.get("new_start_s"):
                s["start_s"] = float(o["new_start_s"])
            if o.get("new_end_s"):
                s["end_s"] = float(o["new_end_s"])
            if o.get("caption_text"):
                s["caption_text"] = o["caption_text"]
        else:
            raise SystemExit(f"unknown override action {act!r}")
        s["source"] = "ocr+manual"
        s["note"] = o.get("note", "")
    return sorted(out, key=lambda s: (s["video_id"], float(s["start_s"])))


def main() -> None:
    index = {r["video_id"]: r for r in read_csv(INDEX)}
    order = list(index)
    raw = []
    for vid in order:
        vsegs = [s for s in read_csv(RAW_SEGS / f"{vid}.csv") if (s["caption_text"] or "").strip()]  # empty = no text
        for s in vsegs:
            raw.append({"video_id": vid, "caption_text": s["caption_text"], "start_s": float(s["start_s"]),
                        "end_s": float(s["end_s"]), "ocr_confidence": s["ocr_confidence"], "source": "ocr", "note": ""})
    segs = apply_overrides(raw, read_csv(OVERRIDES))
    segs.sort(key=lambda s: (order.index(s["video_id"]), float(s["start_s"])))
    old = {r["seg_id"]: r for r in read_csv(SEG_CSV)}  # keep active_* from a previous hassan_clips.py run
    rows = []
    counter: dict[str, int] = {}
    for s in segs:
        k = counter.get(s["video_id"], 0)
        counter[s["video_id"]] = k + 1
        sid = f"{s['video_id']}_{k:02d}"
        prev = old.get(sid, {})
        same = prev and abs(float(prev["start_s"]) - float(s["start_s"])) < 1e-3 \
            and abs(float(prev["end_s"]) - float(s["end_s"])) < 1e-3
        rows.append({"seg_id": sid, "video_id": s["video_id"], "topic": index[s["video_id"]]["topic"],
                     "kind": segment_kind(s, float(index[s["video_id"]]["duration_s"])),
                     "caption_text": s["caption_text"], "start_s": f"{float(s['start_s']):.3f}",
                     "end_s": f"{float(s['end_s']):.3f}",
                     "active_start_s": prev.get("active_start_s", "") if same else "",
                     "active_end_s": prev.get("active_end_s", "") if same else "",
                     "active_method": prev.get("active_method", "") if same else "",
                     "ocr_confidence": s["ocr_confidence"], "source": s["source"], "note": s["note"]})
    with open(SEG_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SEG_FIELDS)
        w.writeheader()
        w.writerows(rows)

    vocab = {r["word_id"]: r["english_label"] for r in read_csv(ROOT / "configs" / "test_pairs_100.csv")}
    aliases = load_aliases()
    cands: dict[str, list] = {}
    for r in rows:
        if r["kind"] != "word":
            continue
        m = match_caption(r["caption_text"], vocab, aliases)
        if m:
            cands.setdefault(m.word_id, []).append((m, r))
    old_pairs = {r["word_id"]: r for r in read_csv(PAIRS_CSV)}
    pairs = []
    for wid in vocab:
        if wid not in cands:
            continue
        c = sorted(cands[wid], key=lambda mr: (mr[0].quality != "strong", -float(mr[1]["ocr_confidence"] or 1.0)))
        m, r = c[0]
        prev = old_pairs.get(wid, {})
        keep = prev.get("seg_id") == r["seg_id"]
        a0 = r["active_start_s"] or r["start_s"]
        a1 = r["active_end_s"] or r["end_s"]
        pairs.append({"word_id": wid, "english_label": vocab[wid], "hassan_caption": r["caption_text"],
                      "video_id": r["video_id"], "start": a0, "end": a1, "match_quality": m.quality,
                      "rule": m.rule, "seg_id": r["seg_id"], "caption_start": r["start_s"], "caption_end": r["end_s"],
                      "clip_path": f"data/raw/hassan/clips/{r['seg_id']}.mp4",
                      "npz_path": f"data/landmarks/hassan/{r['seg_id']}.npz",
                      "start_frame": prev.get("start_frame", "") if keep else "",
                      "end_frame": prev.get("end_frame", "") if keep else "",
                      "other_candidates": "|".join(f"{x[1]['seg_id']}:{x[1]['caption_text']}:{x[0].quality}" for x in c[1:]),
                      "note": prev.get("note", "") if keep else ""})
    with open(PAIRS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_FIELDS)
        w.writeheader()
        w.writerows(pairs)
    n_s = sum(p["match_quality"] == "strong" for p in pairs)
    kinds = {k: sum(r["kind"] == k for r in rows) for k in ("word", "title", "outro", "other")}
    print(f"{len(rows)} segments in {len(counter)} videos {kinds}; {len(pairs)} of our {len(vocab)} words matched "
          f"({n_s} strong, {len(pairs) - n_s} weak)")
    unmatched = sorted({normalize_caption(r["caption_text"]) for r in rows if r["kind"] == "word"} -
                       {normalize_caption(p["hassan_caption"]) for p in pairs})
    print("unmatched captions:", "; ".join(unmatched))


if __name__ == "__main__":
    main()
