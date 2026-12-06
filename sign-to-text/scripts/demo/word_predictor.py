"""Answer server of the laptop test (run by the TRAINING environment, .venv: torch, no MediaPipe).

Started by scripts/demo/webcam_word_test.py. Loads a saved word model once, then reads one line per clip from stdin
(the path of a points file written by the camera side) and writes one JSON line with the answers. The clip is
prepared and scored exactly as a test clip in scripts/psl_sent/x_train_run.py (prepare -> to_features -> model ->
one_sign_scores), whole clip, no cut.

    .venv\\Scripts\\python -I scripts\\demo\\word_predictor.py --model <model.pt> [--closed <words.json>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.k_data import one_sign_scores  # noqa: E402
from rumooz_ml.psl_sent.model import SignCTC  # noqa: E402
from rumooz_ml.psl_sent.pack import RawClip, prepare  # noqa: E402


def say(obj) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--closed", default=None, help="JSON list of words: also give the best answer among these only")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--groups", default=None, help="JSON {'groups': [{'show', 'tokens'}]}: labels that are one sign; "
                                                   "their shares are added and shown under 'show'")
    a = ap.parse_args()
    torch.set_num_threads(2)
    d = torch.load(a.model, map_location="cpu", weights_only=True)
    tokens = list(d["tokens"])
    kw = {k: v for k, v in (d.get("model_kwargs") or {}).items() if k != "n_signs"}
    model = SignCTC(len(tokens), **kw)
    model.load_state_dict(d["state_dict"], strict=True)
    model.eval()
    idx = {t: i for i, t in enumerate(tokens)}
    closed = None
    if a.closed:
        words = json.loads(Path(a.closed).read_text(encoding="utf-8"))
        closed = np.array([idx[w] for w in words if w in idx], dtype=np.int64)
    groups = []                                   # [(name shown, index kept, indices added to it)]
    if a.groups:
        seen = set()
        for g in json.loads(Path(a.groups).read_text(encoding="utf-8"))["groups"]:
            ix = [idx[t] for t in g["tokens"] if t in idx]
            if len(ix) < 2:
                continue
            if seen & set(ix):
                raise ValueError(f"a label is in two groups: {g['tokens']}")
            seen |= set(ix)
            groups.append((str(g["show"]), ix[0], ix[1:]))
    say({"ready": True, "words": len(tokens), "closed": int(len(closed)) if closed is not None else 0,
         "groups": len(groups)})
    for line in sys.stdin:
        path = line.strip()
        if not path:
            continue
        if path == "quit":
            break
        try:
            with np.load(path, allow_pickle=False) as z:
                xy = np.asarray(z["xy75"], dtype=np.float32)
                vis = np.asarray(z["vis"], dtype=np.float32)
                t_ms = np.asarray(z["t_ms"], dtype=np.float64) if "t_ms" in z.files else None
                fps, width, height = float(z["fps"]), int(z["width"]), int(z["height"])
            n = xy.shape[0]
            clip = prepare(RawClip("live", "live", "", path, xy, vis, t_ms, fps, width, height, 0, n - 1, False))
            feats = to_features(clip.seq)
            with torch.no_grad():
                x = torch.from_numpy(np.ascontiguousarray(feats))[None]
                logits, ol = model(x, torch.tensor([len(feats)]))
                logp = logits[0, :int(ol[0])].float().log_softmax(-1).numpy()
            sc = one_sign_scores(logp)
            order = np.argsort(-sc, kind="stable")[:a.top]
            m = sc.max()
            share = np.exp(sc - m)
            share = share / share.sum()
            out = {"ok": True, "frames_in": int(n), "frames_25": int(len(feats)),
                   "top": [[tokens[i], round(float(share[i]) * 100, 1)] for i in order]}
            if groups:                            # one sign, several labels: add the shares, show one name
                out["top_raw"] = out["top"]
                merged = share.copy()
                shown = {}
                for name, keep, rest in groups:
                    merged[keep] = share[keep] + share[rest].sum()
                    merged[rest] = 0.0
                    shown[keep] = name
                mo = np.argsort(-merged, kind="stable")[:a.top]
                out["top"] = [[shown.get(int(i), tokens[i]), round(float(merged[i]) * 100, 1)] for i in mo]
            if closed is not None and len(closed):
                cs = sc[closed]
                co = np.argsort(-cs, kind="stable")[:3]
                cshare = np.exp(cs - cs.max())
                cshare = cshare / cshare.sum()
                out["closed_top"] = [[tokens[closed[i]], round(float(cshare[i]) * 100, 1)] for i in co]
            say(out)
        except Exception as e:  # noqa: BLE001  (the camera side shows the message and goes on)
            say({"ok": False, "error": f"{type(e).__name__}: {e}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
