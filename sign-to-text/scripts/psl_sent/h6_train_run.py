r"""ONE run of stage H, part 6 (PSL_SENTENCE_PLAN.md, Addendum 79): part 4's run H4_MIX_front_HFAD3 again, with the
model saved (part 4 did not save it). Three HFAD people stay out of the training (hfad_m1, person205, person255).

    python -I scripts/psl_sent/h6_train_run.py --h6-variant MIX \
        --h-pack <psl_sent_h_points_v1.npz> --h-arm front --part x1 --arm p0 --held-out HFAD3 --steps 27658 \
        --name H6_MIX_front_HFAD3_27658 --out <runs>/<name> [every other option of h_train_run.py]

How: h4_train_run.patch("MIX") wraps x_train_run exactly as in part 4 (H4Composer with clip_share 0.5, all points,
the full score lists of the tests kept in scores.npz); then h_train_run runs. The seed is the training seed of
stage X (0), as in part 4. No file of stage X, H, H4 or H5 is edited.
The model: x_train_run refuses --save-model when a signer is held out, so this wrapper writes model.pt itself, right
after the training and before the tests are decoded (the place where x_train_run saves): the same keys as stage X's
file (state_dict, tokens, settings, model_kwargs); "settings" holds this run's name, seed, steps and held-out people
(the full settings are in settings.json, whose own flag model_saved stays false).
After a finished run h6_run.json is written (variant, clip_share, seed, word shares, model hash, code hashes).
Exit codes: those of x_train_run.py; 2 for a refused call; 3 for a wrong seed.
"""
from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

PLAN = "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 79"
ARM, HELD, H4_VARIANT = "front", "HFAD3", "MIX"
VARIANTS = {"MIX": 0}                             # variant -> added to the training seed


def run_name(variant: str, steps: int = 27658) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; one of {sorted(VARIANTS)}")
    return f"H6_{variant}_{ARM}_{HELD}_{int(steps)}"


def checked(argv) -> tuple[str, list]:
    """-> (variant, the options for h_train_run); ValueError for a refused call."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--h6-variant", required=True)
    h, rest = ap.parse_known_args(argv)
    run_name(h.h6_variant)
    for flag, want in (("--h-arm", ARM), ("--held-out", HELD)):
        if flag not in rest or rest[rest.index(flag) + 1] != want:
            raise ValueError(f"a stage-H6 run is {flag} {want}")
    for flag in ("--seed", "--save-model", "--h-people", "--h-limit", "--h4-variant"):
        if flag in rest:
            raise ValueError(f"{flag} is not an option of a stage-H6 run")
    if "--out" not in rest:
        raise ValueError("--out missing")
    return h.h6_variant, rest


def main(argv=None) -> int:
    try:
        variant, rest = checked(argv)
    except ValueError as e:
        print(f"REFUSED: {e}")
        return 2
    import h4_train_run as H4R                    # imports h_train_run and x_train_run (torch)
    from rumooz_ml.psl_sent.b_data import RefusedError
    from rumooz_ml.psl_sent.x_data import X1_SEED

    X, HT = H4R.X, H4R.HT
    out = Path(rest[rest.index("--out") + 1])
    seed = X1_SEED + VARIANTS[variant]
    rest = rest + (["--seed", str(seed)] if seed != X1_SEED else [])
    already = (out / "done.json").exists()
    X.OWN = set(X.OWN) | {"scores.npz", "h_run.json", "h6_run.json", "model.pt"}
    try:
        H4R.patch(H4_VARIANT)
    except (RefusedError, ValueError) as e:
        print(f"REFUSED: {e}")
        return 2
    h4_decode, x_make, kept = X.decode_tests, X.make_x1_model, {}

    def make_x1_model(a, n_tokens, sd):
        model, kw, init = x_make(a, n_tokens, sd)
        kept.update(kw=dict(kw), seed=int(sd))
        return model, kw, init

    def decode_tests(model, a, tests, closed, tokens, device, people=None, halves=None):
        import torch
        note = {"stage": "H6", "plan": PLAN, "name": a.name or Path(a.out).name, "part": a.part, "arm": a.arm,
                "held_out": HELD, "h6_variant": variant, "clip_share": H4R.STATE.get("clip_share"),
                "seed": kept.get("seed"), "steps": a.steps, "batch": a.batch, "max_len": a.max_len,
                "n_tokens": len(tokens), "full_settings": "settings.json beside this file"}
        torch.save({"state_dict": model.state_dict(), "tokens": tokens, "settings": note,
                    "model_kwargs": {"n_signs": len(tokens), **kept["kw"]}}, Path(a.out) / "model.pt")
        print(f"stage H6: model.pt written ({(Path(a.out) / 'model.pt').stat().st_size} bytes)", flush=True)
        return h4_decode(model, a, tests, closed, tokens, device, people=people, halves=halves)

    X.make_x1_model, X.decode_tests = make_x1_model, decode_tests
    rc = HT.main(rest)
    if rc == 0 and not already and (out / "done.json").exists():
        st = H4R.STATE
        if st.get("seed") != seed or st.get("clip_share") != H4R.H4.CLIP_SHARE:
            print(f"FAILED: seed {st.get('seed')} (wanted {seed}) or clip share {st.get('clip_share')}")
            return 3
        files = [ROOT / "rumooz_ml/psl_sent/h4_data.py", ROOT / "rumooz_ml/psl_sent/l_data.py",
                 ROOT / "rumooz_ml/psl_sent/h_data.py", HERE / "h_train_run.py", HERE / "h4_train_run.py",
                 HERE / "h6_train_run.py"]
        if not (out / "model.pt").exists():
            print("FAILED: model.pt was not written")
            return 3
        doc = dict(st, stage="H6", plan=PLAN, h6_variant=variant, held=HELD, model_saved=True,
                   model_pt_sha256=X.sha256(out / "model.pt"), scores_sha256=X.sha256(out / "scores.npz"),
                   code={str(p.relative_to(ROOT)).replace("\\", "/"): X.sha256(p) for p in files})
        (out / "h6_run.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
