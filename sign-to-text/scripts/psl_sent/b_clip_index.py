r"""Stage B clip index (PSL_SENTENCE_PLAN.md, Addendum 7, B.1): ONE ROW PER USABLE CLIP.

    .venv\Scripts\python -I scripts\psl_sent\b_clip_index.py

Re-runnable: it lists the sources again every time (new Kaggle chunk zips are picked up) and overwrites only its
own outputs: data/manifests/psl_b_clip_index.csv and data/manifests/psl_b_clip_index_summary.json.

Sources (all from the common extractor; every point file opened with allow_pickle=False, chunk zips read in place):
  hfad           775 single signs x 3 people (hfad_m1, person205, person255), whole file; signing part from the
                 stage-A clip index (data/manifests/psl_clip_index.csv)
  hfad_sentence  the 39 HFAD real sentence clips, whole file; label = the lemmas of the mapping's sign list
  dict           psl.org.pk dictionary videos: data/raw/kaggle_extract/chunks/*/out/psl_dict_points__*.zip
                 (members <category>/<id>-<slug>[_v<n>].npz) and the 100 older files in
                 data/landmarks/tasks/psl_dictionary/<category>/<id>-<slug>.npz (a chunk copy wins). Each video
                 shows the sign twice: two rows when it splits cleanly, else one row flagged reps_unclear
                 (rumooz_ml/psl_sent/b_reps.split_dictionary, using psl_data_common.segment_sign)
  cslr           CSLRPSL2024 clips (data/manifests/cslrpsl2024_clips.csv), whole file; label from
                 configs/psl_sent/cslr_glosses.csv (matched by folder name)
  fesf           psl.org.pk sentence videos (data/landmarks/tasks_full/fesf_sentences/65-sentences), two rows when
                 they split cleanly (b_reps.split_sentence); label = the keyword GUESS of
                 data/manifests/fesf_sentence_keywords.csv (content_lemmas)
Lemmas go through b_data.alias (the HFAD sign `me` is i (me), Addendum 7 v2). Dictionary words are taken only when the word table (data/manifests/psl_word_table.csv) has the sign id with
kind != sentence and test_only = 0; others are counted as skipped.

Columns: clip_id, source, person (hfad_m1 / person205 / person255 / psl_dict / unknown), npz ('zip:<zip>!<member>'
inside a chunk zip), start, end (the clip inside the file, inclusive; rest around a repetition included),
sign_start, sign_end (signing part, inclusive, file frames), n_frames_file, fps, width, height, sign_id, lemma
(single signs), label (JSON list of tokens, sentences), group (video / sentence the clip belongs to), repetition
(1, 2; 0 = whole video), split_hint (CSLR: held_out_in of cslr_glosses.csv = R1 / R2 / R3 or empty), flags.
Single signs are kept only when the word table's kind is word, number or letter (Addendum 7 v2, B.2: no brand
names or famous people); the others are counted in the summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import psl_data_common as C  # noqa: E402  (data helper's cut rule, not edited)

from rumooz_ml.psl_sent import schema as S  # noqa: E402
from rumooz_ml.psl_sent.b_io import SourceReader, list_zip_npz, zip_spec  # noqa: E402
from rumooz_ml.psl_sent.b_labels import parse_keyword_list, parse_label_tokens  # noqa: E402
from rumooz_ml.psl_sent.b_data import alias  # noqa: E402
from rumooz_ml.psl_sent.b_reps import split_dictionary, split_sentence  # noqa: E402
from rumooz_ml.psl_sent.folds import read_hfad_glosses, read_real_sentences  # noqa: E402

OUT = "data/manifests/psl_b_clip_index.csv"
SUMMARY = "data/manifests/psl_b_clip_index_summary.json"
WORD_TABLE = "data/manifests/psl_word_table.csv"
CHUNKS = "data/raw/kaggle_extract/chunks"
OLD_DICT = "data/landmarks/tasks/psl_dictionary"
CSLR_CLIPS = "data/manifests/cslrpsl2024_clips.csv"
CSLR_GLOSSES = "configs/psl_sent/cslr_glosses.csv"
FESF_DIR = "data/landmarks/tasks_full/fesf_sentences/65-sentences"
FESF_KEYWORDS = "data/manifests/fesf_sentence_keywords.csv"
COLS = ["clip_id", "source", "person", "npz", "start", "end", "sign_start", "sign_end", "n_frames_file", "fps",
        "width", "height", "sign_id", "lemma", "label", "group", "repetition", "split_hint", "flags"]
SIGN_KINDS = ("word", "number", "letter")
DICT_NAME = re.compile(r"^(\d+)-(.+?)(?:_v(\d+))?\.npz$", re.IGNORECASE)


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def meta_fps(pts) -> float:
    fps = pts.meta.get("fps") or 25.0
    return float(fps) if float(fps) > 0 else 25.0


def row(**kw) -> dict:
    r = {c: "" for c in COLS}
    r.update({k: v for k, v in kw.items() if v is not None})
    if isinstance(r.get("flags"), list):
        r["flags"] = ";".join(dict.fromkeys(f for f in r["flags"] if f))
    return r


# ------------------------------------------------------------------ HFAD
def hfad_rows(word: dict, summary: dict) -> list[dict]:
    idx = {r[S.CI_ID]: r for r in read_csv(ROOT / S.CLIP_INDEX)}
    real = {r.gloss: r for r in read_real_sentences(ROOT)}
    out, missing = [], 0
    for signer in S.SIGNERS:
        for g in read_hfad_glosses(ROOT):
            key, rel = S.clip_key(signer, g), S.clip_relpath(signer, g)
            ci = idx.get(key)
            if ci is None or not (ROOT / rel).exists():
                missing += 1
                continue
            t = int(ci[S.CI_NFRAMES])
            common = dict(person=signer, npz=rel, start=0, end=t - 1, n_frames_file=t, fps=ci["fps"],
                          width=ci["width"], height=ci["height"], sign_id=f"hfad:{g}", group=f"hfad:{g}")
            if g in real:
                comps = real[g].components
                lab = [alias(word[f"hfad:{c}"]["lemma"]) for c in comps] if comps else []
                out.append(row(clip_id=key, source="hfad_sentence", sign_start=0, sign_end=t - 1,
                               label=json.dumps(lab) if lab else "", flags=[] if lab else ["no_sign_list"], **common))
                continue
            w = word.get(f"hfad:{g}")
            if w is not None and w["kind"] not in SIGN_KINDS:
                summary["hfad_skipped_kind"] = summary.get("hfad_skipped_kind", 0) + 1
                continue
            ok = int(ci[S.CI_OK])
            out.append(row(clip_id=key, source="hfad", sign_start=int(ci[S.CI_START]) if ok else 0,
                           sign_end=int(ci[S.CI_END]) if ok else t - 1, lemma=alias(w["lemma"]) if w else "",
                           flags=([] if ok else ["segment_not_ok:" + (ci.get("segment_reason") or "")])
                           + ([] if w else ["no_word_table_row"]), **common))
    summary["hfad_missing_files"] = missing
    return out


# ------------------------------------------------------------------ dictionary
def dict_sources() -> tuple[list[tuple[str, str, str]], dict]:
    """(category, file name, source spec) of every dictionary video; a chunk copy wins over an older file."""
    found, info = {}, {"chunk_zips": [], "chunk_zips_unreadable": [], "old_files": 0, "old_replaced_by_chunk": 0}
    old = sorted((ROOT / OLD_DICT).glob("*/*.npz"))
    for p in old:
        found[(p.parent.name, p.name)] = p.relative_to(ROOT).as_posix()
    info["old_files"] = len(old)
    for z in sorted((ROOT / CHUNKS).glob("*/out/psl_dict_points__*.zip")):
        rel = z.relative_to(ROOT).as_posix()
        try:
            members = list_zip_npz(z)
        except Exception as e:  # noqa: BLE001  (a zip still being copied)
            info["chunk_zips_unreadable"].append(f"{rel}: {e!r}")
            continue
        info["chunk_zips"].append(rel)
        for m in members:
            parts = m.split("/")
            if len(parts) < 2:
                continue
            k = (parts[-2], parts[-1])
            if k in found and not found[k].startswith("zip:"):
                info["old_replaced_by_chunk"] += 1
            found[k] = zip_spec(rel, m)
    # An older file can be the same video as a chunk file with another name (`4079-teacher.npz` is the chunk's
    # `4079-teacher_v1.npz`, bit for bit). Drop an older file when a chunk holds its word id in the same category.
    chunk_ids = {(c, f.split("-")[0]) for (c, f), s in found.items() if s.startswith("zip:")}
    same = [k for k, s in found.items() if not s.startswith("zip:") and (k[0], k[1].split("-")[0]) in chunk_ids]
    for k in same:
        del found[k]
    info["old_dropped_same_word_id"] = len(same)
    return [(c, f, s) for (c, f), s in sorted(found.items())], info


def dict_rows(word: dict, reader: SourceReader, summary: dict) -> list[dict]:
    srcs, info = dict_sources()
    summary["dict_sources"] = info
    out, skipped, videos, clean = [], Counter(), 0, 0
    reasons = Counter()
    for cat, fname, spec in srcs:
        m = DICT_NAME.match(fname)
        if not m or cat.startswith("65-"):
            skipped["name_or_sentence_category"] += 1
            continue
        sid = f"psl:{m.group(1)}"
        w = word.get(sid)
        if w is None:
            skipped["no_word_table_row"] += 1
            continue
        if w["kind"] not in SIGN_KINDS or w["test_only"] == "1":
            skipped["kind_" + w["kind"] if w["test_only"] != "1" else "test_only"] += 1
            continue
        try:
            pts = reader.load(spec)
        except Exception as e:  # noqa: BLE001
            skipped["unreadable"] += 1
            print("UNREADABLE", spec, repr(e))
            continue
        fps = meta_fps(pts)
        wd, ht = pts.meta.get("width") or 1, pts.meta.get("height") or 1
        pieces, rinfo = split_dictionary(pts.xy75, fps, wd, ht, C.segment_sign)
        videos += 1
        clean += bool(rinfo["clean"])
        reasons[rinfo["rule_reason"] or ("clean" if rinfo["clean"] else f"n_runs={rinfo['n_runs']}")] += 1
        stem = fname[:-4]
        for p in pieces:
            out.append(row(clip_id=f"dict/{cat}/{stem}#r{p.repetition}", source="dict", person="psl_dict", npz=spec,
                           start=p.start, end=p.end, sign_start=p.sign_start, sign_end=p.sign_end,
                           n_frames_file=pts.n_frames, fps=round(fps, 4), width=wd, height=ht, sign_id=sid,
                           lemma=alias(w["lemma"]), group=f"dict/{cat}/{stem}", repetition=p.repetition,
                           flags=p.flags + ([f"variant_v{m.group(3)}"] if m.group(3) else [])))
    summary["dict_skipped"] = dict(skipped)
    summary["dict_videos"] = videos
    summary["dict_videos_clean_split"] = clean
    summary["dict_split_outcomes"] = dict(reasons)
    return out


# ------------------------------------------------------------------ CSLRPSL2024
def cslr_rows(reader: SourceReader, summary: dict) -> list[dict]:
    gl = {r["folder"].strip().lower(): r for r in read_csv(ROOT / CSLR_GLOSSES)}
    out, unmatched, mismatch = [], [], 0
    seen = Counter()
    for c in read_csv(ROOT / CSLR_CLIPS):
        g = gl.get(c["folder"].strip().lower())
        if g is None:
            unmatched.append(c["file"])
            continue
        if c["sentence_no"] and c["sentence_no"] != g["sentence_no"]:
            mismatch += 1
        pts = reader.load(c["npz_path"])
        fps = meta_fps(pts)
        wd, ht = pts.meta.get("width") or c["width"], pts.meta.get("height") or c["height"]
        seg = C.segment_sign(pts.xy75, fps, float(wd), float(ht), repeats=False)
        t = pts.n_frames
        ok = bool(seg["segment_ok"])
        cid = f"cslr/{c['file']}"
        seen[cid] += 1
        if seen[cid] > 1:
            cid = f"{cid}~{seen[cid]}"
        out.append(row(clip_id=cid, source="cslr", person="unknown", npz=c["npz_path"], start=0, end=t - 1,
                       sign_start=int(seg["sign_start"]) if ok else 0, sign_end=int(seg["sign_end"]) if ok else t - 1,
                       n_frames_file=t, fps=round(fps, 4), width=wd, height=ht,
                       label=json.dumps(parse_label_tokens(g["lemmas"])), group=f"cslr:{g['sentence_no']}",
                       repetition=0, split_hint=g.get("held_out_in", ""),
                       flags=[] if ok else ["segment_not_ok:" + (seg.get("reason") or "")]))
    summary["cslr_unmatched"] = unmatched
    summary["cslr_sentence_no_mismatch"] = mismatch
    return out


# ------------------------------------------------------------------ psl.org.pk sentences
def fesf_rows(reader: SourceReader, summary: dict) -> list[dict]:
    kw = {r["word_id"]: r for r in read_csv(ROOT / FESF_KEYWORDS)}
    out, clean, n = [], 0, 0
    for p in sorted((ROOT / FESF_DIR).glob("*.npz")):
        wid = p.name.split("-")[0]
        k = kw.get(wid)
        lab = [alias(x) for x in parse_keyword_list(k["content_lemmas"])] if k else []
        pts = reader.load(p.relative_to(ROOT).as_posix())
        fps = meta_fps(pts)
        wd, ht = pts.meta.get("width") or 1, pts.meta.get("height") or 1
        pieces, info = split_sentence(pts.xy75, fps, wd, ht, C.segment_sign)
        n += 1
        clean += bool(info["clean"])
        for pc in pieces:
            out.append(row(clip_id=f"fesf/{p.stem}#r{pc.repetition}", source="fesf", person="unknown",
                           npz=p.relative_to(ROOT).as_posix(), start=pc.start, end=pc.end, sign_start=pc.sign_start,
                           sign_end=pc.sign_end, n_frames_file=pts.n_frames, fps=round(fps, 4), width=wd, height=ht,
                           sign_id=f"psl:{wid}", label=json.dumps(lab) if lab else "", group=f"fesf:{wid}",
                           repetition=pc.repetition,
                           flags=pc.flags + ([] if k else ["no_keyword_row"]) + ([] if lab else ["no_label"])))
    summary["fesf_videos"] = n
    summary["fesf_videos_clean_split"] = clean
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / OUT))
    ap.add_argument("--summary", default=str(ROOT / SUMMARY))
    ap.add_argument("--sources", default="hfad,dict,cslr,fesf")
    a = ap.parse_args(argv)
    want = set(a.sources.split(","))
    word = {r["sign_id"]: r for r in read_csv(ROOT / WORD_TABLE)}
    summary: dict = {}
    rows: list[dict] = []
    with SourceReader(ROOT) as reader:
        if "hfad" in want:
            rows += hfad_rows(word, summary)
        if "dict" in want:
            rows += dict_rows(word, reader, summary)
        if "cslr" in want:
            rows += cslr_rows(reader, summary)
        if "fesf" in want:
            rows += fesf_rows(reader, summary)
    ids = Counter(r["clip_id"] for r in rows)
    dup = [k for k, v in ids.items() if v > 1]
    if dup:
        raise SystemExit(f"duplicate clip ids: {dup[:5]}")
    summary["rows_per_source"] = dict(Counter(r["source"] for r in rows))
    summary["frames_per_source"] = {s: sum(int(r["end"]) - int(r["start"]) + 1 for r in rows if r["source"] == s)
                                    for s in summary["rows_per_source"]}
    summary["frames_total"] = sum(summary["frames_per_source"].values())
    summary["rows_with_flag"] = dict(Counter(f.split(":")[0] for r in rows for f in r["flags"].split(";") if f))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    Path(a.summary).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("cslr_unmatched",)}, indent=1))
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
