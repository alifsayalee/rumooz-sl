"""Answer the saved points of a live session again (run by the TRAINING environment, .venv), with the same-sign groups
of configs/demo/same_sign.json, and count what a "not sure" cut-off would show. No camera, no video: only the points
files that scripts/demo/webcam_word_test.py saved next to its log.

    .venv\\Scripts\\python -I scripts\\demo\\rescore_live_log.py data\\raw\\live_test\\answers_live.csv --right-first 71 \\
        --right-words mother,papa,brother,sister,son,daughter,black,white,banana,water

--right-first N and --right-words: among the first N tries, the tries whose FIRST answer in the log is one of the
words are the ones the signer judged right (Ali, 6 Dec 2026: 48 tries); the other tries of the first N are his
boundary tries; the tries after N are not signs (he was away from signing).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "data/raw/hfad_rep7/runs_h5/psl_sent_h5_runs/H5_MIX_front_ALL_27658/model.pt"   # Addendum 78 (Ali, 11 Dec)
OLD_MODEL = ROOT / "results/kaggle_alifsayali_rumooz-psl-sent-x/psl_sent_x_runs/X1_p0_ALL_27658/model.pt"   # until 11 Dec
GROUPS = ROOT / "configs/demo/same_sign.json"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--right-first", type=int, default=0)
    ap.add_argument("--right-words", default="")
    ap.add_argument("--cuts", default="30,40,50,60,70")
    ap.add_argument("--model", default=str(MODEL), help="the word model (default: the demo's)")
    a = ap.parse_args()
    log = Path(a.log)
    rows = list(csv.DictReader(open(log, encoding="utf-8", newline="")))
    words = {w.strip() for w in a.right_words.split(",") if w.strip()}
    shown = {}
    for g in json.loads(GROUPS.read_text(encoding="utf-8"))["groups"]:
        for t in g["tokens"]:
            shown[t] = g["show"]
    p = subprocess.Popen([sys.executable, "-I", str(ROOT / "scripts/demo/word_predictor.py"), "--model", str(a.model),
                          "--groups", str(GROUPS)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                         encoding="utf-8")

    def read():
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("the answer side ended")
            if line.strip().startswith("{"):
                return json.loads(line)

    print("answer side:", read())
    kinds = {"right": [], "boundary": [], "after": []}
    changed = 0
    for i, r in enumerate(rows):
        old = json.loads(r["answers"]) if r["answers"] not in ("", "null") else []
        f = log.parent / r["file"]
        if not old or not f.exists():
            print("skipped", r["file"])
            continue
        p.stdin.write(str(f) + "\n")
        p.stdin.flush()
        new = read()
        if not new.get("ok"):
            print("could not answer", r["file"], new.get("error"))
            continue
        if [w for w, _ in new["top_raw"]] != [w for w, _ in old]:
            print("NOTE: the answers differ from the log for", r["file"])
        w0, s0 = old[0][0], float(old[0][1])
        w1, s1 = new["top"][0][0], float(new["top"][0][1])
        if (w1, round(s1)) != (w0, round(s0)):
            changed += 1
        kind = "after" if (a.right_first and i >= a.right_first) else ("right" if w0 in words else "boundary")
        kinds[kind].append({"old": w0, "old_share": s0, "new": w1, "share": s1, "same_word": shown.get(w0, w0) == w1})
    p.stdin.write("quit\n")
    p.stdin.flush()
    p.wait(timeout=20)
    print(f"tries {len(rows)}; first answer or its share changed by the groups in {changed}")
    cuts = [float(c) for c in a.cuts.split(",")]
    for kind, xs in kinds.items():
        if not xs:
            continue
        sh = [x["share"] for x in xs]
        print(f"\n{kind}: {len(xs)} tries; share of the first answer: min {min(sh):.0f}, median {st.median(sh):.0f}, max {max(sh):.0f}"
              + (f"; first answer still the judged word in {sum(x['same_word'] for x in xs)}" if kind == "right" else ""))
        for c in cuts:
            n = sum(1 for s in sh if s >= c)
            print(f"   cut-off {c:.0f} %: an answer is shown in {n} of {len(xs)}, 'not sure' in {len(xs) - n}")
        if kind == "right":
            for x in xs:
                if x["old"] in shown or x["share"] < 50:
                    print(f"      {x['old']} {x['old_share']:.0f} % -> {x['new']} {x['share']:.0f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
