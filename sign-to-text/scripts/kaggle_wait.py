"""Poll a Kaggle kernel until it is complete / errored / cancelled, then download its output.

    .venv/Scripts/python.exe scripts/kaggle_wait.py alifsayali/rumooz-m3-pilot [--interval 300] [--max-hours 13]
Output goes to results/kaggle_<slug>/ (slug = part after the '/'). Exit code 0 = COMPLETE and output
downloaded, 1 = errored / cancelled / timeout / download failed. The log is also printed (flush) so it
can be run in the background. Never prints the Kaggle token.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = ROOT / ".venv" / "Scripts" / "kaggle.exe"


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def run(args: list[str], timeout: int = 600) -> tuple[int, str]:
    exe = str(KAGGLE) if KAGGLE.exists() else "kaggle"
    p = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).strip()


def parse_status(text: str) -> str:
    m = re.search(r'status\s+"?([A-Za-z_.]+)"?', text)
    tok = (m.group(1) if m else text).upper()
    for key in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED", "NEW"):
        if key in tok:
            return key
    return "UNKNOWN"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel", help="owner/slug, e.g. alifsayali/rumooz-m3-pilot")
    ap.add_argument("--interval", type=int, default=300, help="seconds between polls (default 300)")
    ap.add_argument("--max-hours", type=float, default=13.0, help="give up after this long (default 13)")
    ap.add_argument("--out", help="output folder (default results/kaggle_<slug>)")
    a = ap.parse_args()
    slug = a.kernel.split("/")[-1]
    out = Path(a.out) if a.out else ROOT / "results" / f"kaggle_{slug}"
    deadline = time.time() + a.max_hours * 3600
    last, fails = None, 0
    while True:
        try:
            rc, txt = run(["kernels", "status", a.kernel], timeout=120)
        except subprocess.TimeoutExpired:
            rc, txt = 1, "timeout"
        st = parse_status(txt) if rc == 0 else "UNKNOWN"
        if rc != 0:
            fails += 1
            log(f"status call failed ({fails}): {txt[:200]}")
            if fails >= 12:
                log("too many consecutive failures, giving up")
                return 1
        else:
            fails = 0
            if st != last:
                log(f"{a.kernel}: {st}   ({txt[:200]})")
                last = st
        if st in ("COMPLETE", "ERROR", "CANCEL"):
            break
        if time.time() > deadline:
            log("timeout waiting for the kernel")
            return 1
        time.sleep(a.interval)

    out.mkdir(parents=True, exist_ok=True)
    rc, txt = run(["kernels", "output", a.kernel, "-p", str(out), "-o"], timeout=1800)
    if rc != 0:  # older CLIs lack --force
        rc, txt = run(["kernels", "output", a.kernel, "-p", str(out)], timeout=1800)
    log(f"output download rc={rc} -> {out}")
    if rc != 0:
        log(txt[-500:])
    ok = st == "COMPLETE" and rc == 0
    log("DONE ok" if ok else f"DONE not ok (status {st})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
