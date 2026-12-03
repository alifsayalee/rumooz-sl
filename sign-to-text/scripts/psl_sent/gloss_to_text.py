r"""Turn the recogniser's output (signs in sign order) into a proper sentence with a Claude model.

    .venv\Scripts\python -I scripts\psl_sent\gloss_to_text.py --in <rows.jsonl> --out <out.jsonl> [--model haiku]
    .venv\Scripts\python -I scripts\psl_sent\gloss_to_text.py --gloss "what you school go"

It calls the Claude Code command line in print mode (`claude -p`, no tools), so it uses the account that is
logged in on this computer (run `claude` once in a terminal and log in first). Rows: {"id": ..., "hyp": [signs]}.
Output rows add "english", "urdu", "complete" and "note".

WHAT THIS STEP CAN AND CANNOT DO (plan Addendum 12 and the project log of 3 Dec 2026):
  - it can put a correct sign sequence into natural English and Urdu, and smooth over a doubled or missing
    small word;
  - it CANNOT recover a sign the recogniser did not output. Given `what you` it can only say that the sentence
    is incomplete. The prompt forbids inventing content words, and every row carries "complete": false when the
    signs do not make a full sentence. Always report results with and without this step.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

PROMPT = """You turn the output of a Pakistan Sign Language recogniser into written sentences.

Each input line is a JSON object {"id": ..., "signs": [...]}: the signs the recogniser saw, in the order they
were signed (Urdu-like order: verb last). Notes on the sign names:
- "what" at the very start marks a question (it often stands for "do / did / are / can").
- a name like "cslr:hearing-aid" simply means the sign "hearing aid"; "i (me)" means I / me.
- names such as "ka", "gy", "gi", "hy" are Urdu grammar signs (of, will, is).

For every input line write ONE output line, a JSON object with exactly these keys:
  "id": the same id,
  "english": one natural English sentence that says what the signs say,
  "urdu": the same sentence in Urdu script,
  "complete": true if the signs make a full sentence, false if something is clearly missing,
  "note": "" or a few words on what is missing or doubtful.
Rules:
- Use only the meaning of the given signs. NEVER add a content word (a thing, an action, a quality) that is not
  among the signs, even if a longer sentence would be more usual.
- If the signs are only a fragment (for example just "what you"), translate the fragment literally, set
  "complete" to false and say in "note" what is missing.
- If a sign is doubled by mistake, use it once. Keep names of things as they are.
- Output only the JSON lines, in the same order, nothing else.

Input lines:
"""


def call_claude(text: str, model: str, timeout: int = 300) -> str:
    cwd = tempfile.mkdtemp(prefix="gloss_to_text_")     # an empty folder: no project instructions are loaded
    r = subprocess.run(["claude", "-p", "--model", model, "--tools", ""], input=text, capture_output=True,
                       text=True, encoding="utf-8", cwd=cwd, timeout=timeout, shell=(sys.platform == "win32"))
    if r.returncode != 0 or not r.stdout.strip():
        raise SystemExit(f"claude -p failed (exit {r.returncode}): {(r.stdout or r.stderr).strip()[:300]}\n"
                         "If it says the session expired: run `claude` in a terminal, log in, and try again.")
    return r.stdout


def parse_lines(out: str) -> dict:
    res = {}
    for line in out.splitlines():
        line = line.strip().strip("`")
        if line.startswith("{") and line.endswith("}"):
            try:
                j = json.loads(line)
                res[str(j["id"])] = j
            except (ValueError, KeyError):
                continue
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--gloss", default=None, help="one sign sequence, signs separated by spaces or |")
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--batch", type=int, default=40)
    a = ap.parse_args(argv)
    if a.gloss:
        signs = [s.strip() for s in (a.gloss.split("|") if "|" in a.gloss else a.gloss.split()) if s.strip()]
        rows = [{"id": "0", "hyp": signs}]
    elif a.inp:
        rows = [json.loads(x) for x in Path(a.inp).read_text(encoding="utf-8").splitlines() if x.strip()]
    else:
        ap.error("--in or --gloss is needed")
    out_rows = []
    for i in range(0, len(rows), a.batch):
        part = rows[i:i + a.batch]
        text = PROMPT + "\n".join(json.dumps({"id": str(r["id"]), "signs": r["hyp"]}, ensure_ascii=False) for r in part)
        got = parse_lines(call_claude(text, a.model))
        for r in part:
            g = got.get(str(r["id"]), {})
            out_rows.append({**r, "english": g.get("english"), "urdu": g.get("urdu"),
                             "complete": g.get("complete"), "note": g.get("note")})
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
        print(f"wrote {len(out_rows)} rows to {a.out}")
    else:
        for r in out_rows:
            sys.stdout.buffer.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
