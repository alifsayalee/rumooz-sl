"""Makes src/assets/hero_points.json: the body and hand points of a few verified signs, taken from the
HFAD reference videos (Hamza Foundation Academy for the Deaf, Lahore, CC BY 4.0) with the same MediaPipe
settings the scorer uses. The home page draws them as a moving skeleton. Run again only to change the signs.

    cd learn-to-sign
    .venv\\Scripts\\python frontend\\scripts\\make_hero_points.py aao good dekho
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from scorer.config import LEARNING, load_settings
from scorer.points import extract, read_video

USED = [11, 12, 13, 14, 15, 16] + list(range(33, 75))      # shoulders, arms, both hands (lib/skeleton.ts BONES)
OUT = LEARNING / "frontend" / "src" / "assets" / "hero_points.json"


def main(glosses: list[str]) -> None:
    s = load_settings()
    words = {r["gloss"]: r for r in csv.DictReader((LEARNING / "content" / "words.csv").open(encoding="utf-8"))}
    tested = {r["gloss"]: r["result"] for r in csv.DictReader((LEARNING / "content" / "tested.csv").open(encoding="utf-8"))}
    signs = []
    for g in glosses:
        if tested.get(g) != "yes":
            raise SystemExit(f"{g} is not verified in content/tested.csv")
        frames, t_ms, fps = read_video(Path(s.hfad_videos) / words[g]["video"])
        clip = extract(frames, t_ms, fps, s.task_model)
        xy = clip.xy75.copy()
        xy[:, :, 0] *= clip.width / clip.height              # keep the body's shape: x in the same unit as y
        pts = xy[:, USED][np.isfinite(xy[:, USED]).all(axis=2)]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        size = float((hi - lo).max()) * 1.1
        mid = (lo + hi) / 2
        out = []
        for f in xy:
            row = [None] * 75
            for i in USED:
                p = f[i]
                if np.isfinite(p).all():
                    q = (p - mid) / size + 0.5
                    row[i] = [round(float(q[0]), 3), round(float(q[1]), 3)]
            out.append(row)
        signs.append({"gloss": g, "word": words[g]["word"], "urdu": words[g]["urdu"],
                      "t_ms": [round(float(t)) for t in clip.t_ms], "frames": out})
        print(g, len(out), "frames")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"source": "HFAD pk-hfad-1, CC BY 4.0", "signs": signs}, separators=(",", ":")),
                   encoding="utf-8")
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv[1:] or ["aao", "good", "dekho"])
