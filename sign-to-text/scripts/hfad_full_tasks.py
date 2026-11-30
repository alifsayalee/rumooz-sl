r"""Tasks (HolisticLandmarker) extraction of ALL 788 HFAD dictionary videos.

scripts/tasks_reextract.py covers only the 100 test words (configs/test_pairs_100.csv). This wrapper
reuses its code unchanged and only swaps the job list:

    video   data/raw/hfad/<name>.mp4                     (all 788)
    legacy  data/landmarks/hfad_full/<name>.npz          (made first by extract_landmarks_v2.py)
    out     data/landmarks/tasks_full/hfad_full/<name>.npz

Nothing is written under data/landmarks/hfad or data/landmarks/tasks (inputs of earlier, frozen work).

Run from sign-to-text, after the legacy run:

    .venv-extract\Scripts\python -I scripts\extract_landmarks_v2.py --videos data\raw\hfad --out data\landmarks\hfad_full --workers 1
    .venv-tasks\Scripts\python -I scripts\hfad_full_tasks.py

Options are those of tasks_reextract.py (--limit, --overwrite, --out-root); --sets is ignored.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import tasks_reextract as tr  # noqa: E402

SET = "hfad_full"
LEGACY = tr.LEGACY_ROOT / SET
DEFAULT_OUT = tr.LEGACY_ROOT / "tasks_full"


def plan(sets, out_root=DEFAULT_OUT):
    videos = sorted((ROOT / "data" / "raw" / "hfad").glob("*.mp4"))
    return [{"set": SET, "video": v, "legacy": LEGACY / (v.stem + ".npz"),
             "out": Path(out_root) / SET / (v.stem + ".npz")} for v in videos]


tr.plan = plan

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", str(DEFAULT_OUT)]
    tr.main()
