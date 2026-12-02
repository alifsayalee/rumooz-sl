r"""Stage B: read point files with a trained model and print what it says.

    .venv\Scripts\python -I scripts\psl_sent\b_predict.py --model <run folder or model.pt> <file.npz or folder> ...

Input: point files of the COMMON extractor (the layout of data/landmarks/tasks_full: `lm` (T, 543, 3), `meta`,
optional `vis`, `t_ms`). To get them from videos:

    .venv-tasks\Scripts\python -I scripts\psl_sent\extract_tasks_plain.py --videos <folder with videos> --out <folder>

Each file is read whole and goes through the same steps as a training / test clip: 25 frames per second, the 49
points, the missing rule (b_packing, pack.prepare, features.to_features), then the model and the plain best-path
reading. The model file holds its own sign list. Nothing is written except the lines on the screen (and --csv).
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rumooz_ml.psl_sent.b_io import SourceReader  # noqa: E402
from rumooz_ml.psl_sent.b_packing import StreamingPackWriter, resample_raw_25  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.model import SignCTC, greedy_decode  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402


def load_model(path: Path):
    p = path / "model.pt" if path.is_dir() else path
    d = torch.load(p, map_location="cpu", weights_only=True)
    model = SignCTC(**d["model_kwargs"])
    model.load_state_dict(d["state_dict"])
    model.eval()
    return model, list(d["tokens"]), d.get("settings", {})


def collect(inputs: list[str]) -> list[Path]:
    out = []
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            out += sorted(q for q in p.rglob("*.npz"))
        elif p.suffix == ".npz" and p.exists():
            out.append(p)
        else:
            raise SystemExit(f"not a point file or folder: {s}")
    return out


def make_pack(files: list[Path], work: Path) -> Path:
    """A small pack made exactly like the training pack (whole file per clip)."""
    out = work / "predict_pack.npz"
    w = StreamingPackWriter(out, work / "w")
    with SourceReader(None) as reader:
        for i, f in enumerate(files):
            pts = reader.load(str(f.resolve()))
            fps = float(pts.meta.get("fps") or 0.0)
            if fps <= 0:
                raise SystemExit(f"{f}: no frame rate in the file's meta")
            xy, vis, t25, src_t = resample_raw_25(pts.xy75, pts.vis, pts.t_ms, fps)
            w.add(xy, vis, t25, key=f"in/{i}", signer="unknown", gloss="", src_path=str(f), fps=25.0,
                  width=int(pts.meta.get("width") or 0), height=int(pts.meta.get("height") or 0),
                  sign_start=0, sign_end=len(xy) - 1, segment_ok=True, source="predict", label="", lemma="",
                  group="", repetition=0, flags="", file_start=0, file_end=pts.n_frames - 1, src_sha256=pts.sha256)
    w.close({"stage": "B-predict"})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a run folder (with model.pt) or the model file")
    ap.add_argument("--csv", default=None, help="also write file,frames,output to this csv")
    ap.add_argument("inputs", nargs="+")
    a = ap.parse_args(argv)
    files = collect(a.inputs)
    if not files:
        raise SystemExit("no point file found")
    model, tokens, settings = load_model(Path(a.model))
    print(f"model: {a.model} ({settings.get('arm')}, set {settings.get('set')}, {len(tokens)} signs, "
          f"{settings.get('steps')} steps)")
    work = Path(tempfile.mkdtemp(prefix="b_predict_"))
    rows = []
    try:
        pack = PointsPack(str(make_pack(files, work)))
        with torch.no_grad():
            for i, f in enumerate(files):
                feats = to_features(prepare(pack.raw(f"in/{i}")).seq)
                x = torch.from_numpy(feats)[None]
                logits, ol = model(x, torch.tensor([len(feats)]))
                hyp = [tokens[j - 1] for j in greedy_decode(logits, ol)[0]]
                rows.append((str(f), len(feats), " | ".join(hyp)))
                print(f"{f.name}: {' | '.join(hyp) or '(nothing)'}   [{len(feats)} frames]")
        del pack
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if a.csv:
        with open(a.csv, "w", encoding="utf-8", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["file", "frames_25fps", "output"])
            wr.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
