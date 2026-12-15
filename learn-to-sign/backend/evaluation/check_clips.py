r"""Run the scorer's first steps (points, framing check, movement check) over a set of videos and count.

    python -m evaluation.check_clips --list clips.csv --out ../results/<name>
    python -m evaluation.check_clips --folder <videos> --kind sign --out ../results/<name>

clips.csv columns: path, kind (sign / non_sign), and optionally gloss. Run from learn-to-sign/backend/, in the extraction
environment (mediapipe + opencv).

What it answers: of real signs, how many does the "did they sign" check let through (it should be nearly
all), and of non-signs (hands resting, scratching, waving, talking), how many does it stop (it should be
most). The points of every clip are kept in <out>/points/ so the word model can score the same clips later
without running MediaPipe again.

Writes <out>/checks.csv (one row per clip) and prints a summary.
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from pathlib import Path

from scorer import checks
from scorer.config import load_settings
from scorer.points import extract, load_npz, read_video, save_npz

FIELDS = ["path", "kind", "gloss", "frames", "seconds", "body_share", "hand_frames", "framing", "movement",
          "passed", "sign_start", "sign_end", "ms"]


def clips_from(args) -> list[dict]:
    if args.list:
        with open(args.list, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = [{"path": str(p), "kind": args.kind, "gloss": p.stem.removeprefix("pk-hfad-1_")}
                for p in sorted(Path(args.folder).glob("*.mp4")) + sorted(Path(args.folder).glob("*.webm"))]
    return rows[: args.limit] if args.limit else rows


def check_one(row: dict, out: Path, task_model: Path) -> dict:
    t0 = time.perf_counter()
    npz = out / "points" / (Path(row["path"]).stem + ".npz")
    if npz.exists():
        clip = load_npz(npz)
    else:
        frames, t_ms, fps = read_video(Path(row["path"]))
        clip = extract(frames, t_ms, fps, task_model)
        save_npz(clip, npz)
    f, m = checks.framing(clip), checks.movement(clip)
    return {"path": row["path"], "kind": row["kind"], "gloss": row.get("gloss", ""),
            "frames": f.details["frames"], "seconds": f.details["seconds"], "body_share": f.details["body_share"],
            "hand_frames": f.details["hand_frames"], "framing": f.code, "movement": m.code,
            "passed": int(f.ok and m.ok), "sign_start": m.details["sign_start"], "sign_end": m.details["sign_end"],
            "ms": round((time.perf_counter() - t0) * 1000)}


def summary(rows: list[dict]) -> str:
    lines = []
    for kind in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == kind]
        n_pass = sum(int(r["passed"]) for r in rs)
        why = Counter(r["framing"] if r["framing"] != "ok" else r["movement"] for r in rs if not int(r["passed"]))
        lines.append(f"{kind}: {n_pass} of {len(rs)} passed the checks ({100 * n_pass / len(rs):.1f}%); "
                     f"stopped because: {dict(why) or 'none'}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", help="CSV with path, kind[, gloss]")
    ap.add_argument("--folder", help="folder of .mp4 / .webm videos, all of one kind")
    ap.add_argument("--kind", default="sign", choices=["sign", "non_sign"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not (args.list or args.folder):
        ap.error("give --list or --folder")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = load_settings()
    rows = []
    todo = clips_from(args)
    with (out / "checks.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, row in enumerate(todo, 1):
            try:
                r = check_one(row, out, s.task_model)
            except Exception as e:  # noqa: BLE001  (a broken video is reported, the run goes on)
                r = {"path": row["path"], "kind": row["kind"], "gloss": row.get("gloss", ""),
                     "framing": f"error: {type(e).__name__}: {e}"[:200], "movement": "", "passed": 0}
            rows.append(r)
            w.writerow(r)
            f.flush()
            print(f"\r{i}/{len(todo)}", end="", flush=True)
    print()
    text = summary(rows)
    print(text)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
