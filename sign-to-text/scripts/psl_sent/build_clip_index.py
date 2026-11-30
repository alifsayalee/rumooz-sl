r"""Build data/manifests/psl_clip_index.csv: ONE ROW PER POINT FILE that exists NOW, with the cut points.

    .venv\Scripts\python -I scripts\psl_sent\build_word_table.py      (first: the clip index reads the word table)
    .venv\Scripts\python -I scripts\psl_sent\build_clip_index.py

Folders read (all MediaPipe Tasks HolisticLandmarker 1.2.3), one file at a time, allow_pickle=False:
    data/landmarks/tasks_full/hfad_full/*.npz                 signer hfad_m1   (may still be filling up)
    data/landmarks/hfad_rep_fixed/person205_front/*.npz       signer person205
    data/landmarks/hfad_rep_fixed/person255_front/*.npz       signer person255
    data/landmarks/tasks/psl_dictionary/*/*.npz               signer from meta, else psl_dict
    data/landmarks/tasks/hassan/*.npz                         signer hassan (TEST ONLY)
Re-runnable: it lists the folders again every time, prints how many files it found per folder and
overwrites its own output only. A file that cannot be read (half written) is skipped and counted.

Columns
  clip_id             <signer_id>/<file name without .npz>
  sign_id, lemma, kind   from data/manifests/psl_word_table.csv
  signer_id, source_folder, npz_path (relative to sign-to-text)
  n_frames, fps, width, height
  lhand_share, rhand_share, pose_share   share of frames in which the part was found
  sign_start, sign_end   0-based frame numbers, BOTH INCLUDED: the part of the clip where the person signs.
                         GENEROUS on purpose: from the moment a hand leaves its rest level to the moment it is
                         back (plus 0.08 s on each side), so the way up and the way down are inside.
  sign_frames            sign_end - sign_start + 1
  core_start, core_end   the tight version: the hands are clearly up (a quarter of the way to their top
                         level). It can cut off a low start or end of a sign; use it only as the inner limit.
  segment_ok             1 = the rule decided; 0 = it could not (segment_reason says why; the range is then
                         the whole clip, or first-to-last run for "uneven_runs")
  segment_reason         empty | no_pose | no_motion | no_rest_seen | no_hand_seen | uneven_runs | empty |
                         ref_out_of_range | no_reference
  segment_note           starts_up, ends_up, joined_N_runs, repetition_K_of_N
  segment_source         rule (psl_data_common.segment_sign, see its docstring for the rule in full) |
                         hassan_test_pairs (cut points copied from configs/hassan_test_pairs.csv: the height
                         rule does not fit Hassan, who rests with his hands clasped in front of the belly)
  n_runs, runs           every raised stretch the rule saw, "start-end;start-end" (unpadded). For the
                         dictionary clips these are the repetitions of the sign: each can be used.
  rest_l, rest_r, top_l, top_r   rest level and top level of the left / right wrist, in shoulder widths
                         above the shoulder line (negative = below the shoulders); top is empty for a hand
                         that MediaPipe never found
  max_wrist_speed        fastest wrist movement in the clip, shoulder widths per second
  is_real_sentence       1 = the clip is a whole SENTENCE filmed by HFAD (label in pk-sentence-mapping.json)
  components             its sign sequence where the mapping file gives one (glosses joined by a space)
  is_test_only           1 = never train on it: real sentences and every Hassan clip
  stitch_ok              1 = may be offered as a WORD clip for stitching:
                         kind is not sentence, is_test_only = 0 and segment_ok = 1
  hassan_match_quality   strong / weak from configs/hassan_test_pairs.csv (Hassan clips only)
"""
from __future__ import annotations

import csv
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import psl_data_common as C  # noqa: E402

OUT = ROOT / "data" / "manifests" / "psl_clip_index.csv"
WORDS = ROOT / "data" / "manifests" / "psl_word_table.csv"
LM = ROOT / "data" / "landmarks"
HFAD_PREFIX = "pk-hfad-1_"

COLUMNS = ["clip_id", "sign_id", "lemma", "kind", "signer_id", "source_folder", "npz_path", "n_frames", "fps",
           "width", "height", "lhand_share", "rhand_share", "pose_share", "sign_start", "sign_end", "sign_frames",
           "core_start", "core_end",
           "segment_ok", "segment_reason", "segment_note", "segment_source", "n_runs", "runs", "rest_l", "rest_r",
           "top_l", "top_r", "max_wrist_speed", "is_real_sentence", "components", "is_test_only", "stitch_ok",
           "hassan_match_quality"]


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def npz_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(folder / f for f in os.listdir(folder) if f.endswith(".npz"))


def fmt(x: float, nd: int = 2) -> str:
    return "" if x != x else f"{x:.{nd}f}"


def main() -> None:
    if not WORDS.is_file():
        sys.exit("run build_word_table.py first")
    words = {r["sign_id"]: r for r in read_csv(WORDS)}
    pairs = {r["seg_id"]: r for r in read_csv(ROOT / "configs" / "hassan_test_pairs.csv")}

    jobs: list[tuple[str, Path, str]] = []  # (kind of folder, file, default signer)
    found = {}
    for tag, folder, signer in (("hfad", LM / "tasks_full" / "hfad_full", "hfad_m1"),
                                ("hfad", LM / "hfad_rep_fixed" / "person205_front", "person205"),
                                ("hfad", LM / "hfad_rep_fixed" / "person255_front", "person255")):
        files = npz_files(folder)
        found[str(folder.relative_to(ROOT)).replace("\\", "/")] = len(files)
        jobs += [(tag, f, signer) for f in files]
    dict_root = LM / "tasks" / "psl_dictionary"
    dict_files = []
    if dict_root.is_dir():
        for sub in sorted(os.listdir(dict_root)):
            if (dict_root / sub).is_dir():
                dict_files += npz_files(dict_root / sub)
    found["data/landmarks/tasks/psl_dictionary"] = len(dict_files)
    jobs += [("dict", f, "psl_dict") for f in dict_files]
    hassan_files = npz_files(LM / "tasks" / "hassan")
    found["data/landmarks/tasks/hassan"] = len(hassan_files)
    jobs += [("hassan", f, "hassan") for f in hassan_files]

    rows, unreadable, unknown_sign = [], [], []
    for tag, path, default_signer in jobs:
        try:
            lm, meta = C.load_npz(path)
        except Exception as exc:  # noqa: BLE001  (file still being written, truncated zip ...)
            unreadable.append((str(path.relative_to(ROOT)), repr(exc)[:80]))
            continue
        stem = path.stem
        t = int(lm.shape[0])
        fps = float(meta.get("fps") or 0.0)
        width, height = int(meta.get("width") or 0), int(meta.get("height") or 0)
        signer = default_signer
        quality = ""
        if tag == "hfad":
            sign_id = "hfad:" + (stem[len(HFAD_PREFIX):] if stem.startswith(HFAD_PREFIX) else stem)
            if default_signer != "hfad_m1" and meta.get("signer"):
                signer = str(meta["signer"])
        elif tag == "dict":
            sign_id = "psl:" + stem.split("-", 1)[0]
            signer = str(meta.get("signer_id") or meta.get("signer") or default_signer)
        else:
            pair = pairs.get(stem)
            wid = (pair or {}).get("word_id") or str(meta.get("word_id") or "")
            sign_id = "psl:" + wid if wid else ""
            quality = (pair or {}).get("match_quality", "")
        w = words.get(sign_id)
        if w is None:
            unknown_sign.append(stem)
        left, right, pose = C.presence(lm)
        if tag == "hassan":
            seg = C.segment_sign(lm, fps, width or 1, height or 1, repeats=True)  # only for the level columns
            pair = pairs.get(stem)
            src = "hassan_test_pairs"
            if pair is None or not pair.get("start_frame") or not pair.get("end_frame"):
                a, b, ok, reason, note = 0, t - 1, 0, "no_reference", ""
            else:
                a, b = int(float(pair["start_frame"])), int(float(pair["end_frame"]))
                if 0 <= a <= b < t:
                    ok, reason, note = 1, "", ""
                else:
                    a, b, ok, reason, note = 0, t - 1, 0, "ref_out_of_range", ""
            n_runs, runs = "", ""
            core_a, core_b = a, b
        else:
            seg = C.segment_sign(lm, fps, width or 1, height or 1, repeats=(tag == "dict"))
            src = "rule"
            a, b, ok, reason, note = seg["sign_start"], seg["sign_end"], seg["segment_ok"], seg["reason"], seg["note"]
            n_runs, runs = seg["n_runs"], ";".join(f"{x}-{y}" for x, y in seg["runs"])
            core_a, core_b = seg["core_start"], seg["core_end"]
        kind = w["kind"] if w else ""
        real_sentence = 1 if (tag == "hfad" and kind == "sentence") else 0
        test_only = 1 if (kind == "sentence" or tag == "hassan" or str(meta.get("is_test_only", "0")) == "1") else 0
        stitch = 1 if (w is not None and kind != "sentence" and not test_only and ok == 1) else 0
        rows.append({
            "clip_id": f"{signer}/{stem}", "sign_id": sign_id, "lemma": w["lemma"] if w else "", "kind": kind,
            "signer_id": signer, "source_folder": str(path.parent.relative_to(ROOT)).replace("\\", "/"),
            "npz_path": str(path.relative_to(ROOT)).replace("\\", "/"), "n_frames": t, "fps": fmt(fps, 3),
            "width": width, "height": height, "lhand_share": fmt(left, 3), "rhand_share": fmt(right, 3),
            "pose_share": fmt(pose, 3), "sign_start": a, "sign_end": b, "sign_frames": b - a + 1,
            "core_start": core_a, "core_end": core_b,
            "segment_ok": ok, "segment_reason": reason, "segment_note": note, "segment_source": src,
            "n_runs": n_runs, "runs": runs, "rest_l": fmt(seg["rest_l"]), "rest_r": fmt(seg["rest_r"]),
            "top_l": fmt(seg["top_l"]), "top_r": fmt(seg["top_r"]), "max_wrist_speed": fmt(seg["max_speed"]),
            "is_real_sentence": real_sentence, "components": w["components"] if (w and real_sentence) else "",
            "is_test_only": test_only, "stitch_ok": stitch, "hassan_match_quality": quality})
        del lm

    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLUMNS)
        wr.writeheader()
        wr.writerows(rows)
    os.replace(tmp, OUT)

    print("wrote", OUT.relative_to(ROOT), "rows", len(rows))
    for k, v in found.items():
        print("  found", v, "npz in", k)
    print("unreadable (skipped):", len(unreadable), unreadable[:5])
    print("files whose sign is not in the word table:", len(unknown_sign), unknown_sign[:10])
    print("per signer:", dict(Counter(r["signer_id"] for r in rows)))
    print("segment_ok by signer:", dict(Counter((r["signer_id"], r["segment_ok"]) for r in rows)))
    print("reasons:", dict(Counter((r["signer_id"], r["segment_reason"]) for r in rows if r["segment_reason"])))
    print("notes:", dict(Counter((r["signer_id"], r["segment_note"]) for r in rows if r["segment_note"])))
    print("is_real_sentence:", dict(Counter(r["signer_id"] for r in rows if r["is_real_sentence"])),
          "with components:", sum(1 for r in rows if r["is_real_sentence"] and r["components"]))
    print("is_test_only:", sum(r["is_test_only"] for r in rows), "stitch_ok:", sum(r["stitch_ok"] for r in rows),
          "by signer", dict(Counter(r["signer_id"] for r in rows if r["stitch_ok"])))


if __name__ == "__main__":
    main()
