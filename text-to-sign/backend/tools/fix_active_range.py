"""
One-off data fix for defect D-09 (Dec 2026): clamp a clip's "active" range to its frames, exactly as the
fixed clean_v4.py / clean_hfad.py now do, without rebuilding the whole library (nothing else changes).

    python backend/tools/fix_active_range.py data/clips_v4 data/clips_v4_miko data/hfad/clips
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HEAD = re.compile(rb'"frames":(\d+),"active":\[(\d+),(\d+)\]')


def needs_fix(f):
    """quick check on the start of the file (clips are written frames-then-active, no spaces)"""
    with open(f, "rb") as fh:
        m = HEAD.search(fh.read(4000))
    if not m:
        return True                       # unusual layout: check it properly below
    n, a0, a1 = map(int, m.groups())
    return not (a0 <= n - 2 and a1 <= n - 1)


for root in map(Path, sys.argv[1:]):
    files = sorted(root.glob("*/*.json"))
    with ThreadPoolExecutor(16) as ex:
        todo = [f for f, bad in zip(files, ex.map(needs_fix, files)) if bad]
    fixed = 0
    for f in todo:
        c = json.loads(f.read_text(encoding="utf-8"))
        if c.get("format") != "psl-avatar-clip":
            continue
        n, (a0, a1) = c["frames"], c["active"]
        b0, b1 = min(a0, n - 2), min(a1, n - 1)
        if (b0, b1) != (a0, a1):
            c["active"] = [b0, b1]
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(c, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            tmp.replace(f)
            fixed += 1
            print(f"  {f.relative_to(root).as_posix()}: active {a0}-{a1} -> {b0}-{b1} (frames {n})")
    print(f"{root}: {len(files)} clips checked, {fixed} fixed")
