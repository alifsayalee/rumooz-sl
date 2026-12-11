r"""ONE run of stage H, part 5 (PSL_SENTENCE_PLAN.md, Addendum 76): the stage-H word model with EVERYBODY in the
training (no HFAD person held out) and the clip draw of part 4's variant MIX; the model is saved.

    python -I scripts/psl_sent/h5_train_run.py --h5-variant MIX|MIX100 \
        --h-pack <psl_sent_h_points_v1.npz> --h-arm front --part x1 --arm p0 --held-out ALL --steps 27658 \
        --name H5_<variant>_front_ALL_27658 --out <runs>/<name> [every other option of h_train_run.py]

How: h4_train_run.patch("MIX") wraps x_train_run exactly as in part 4 (H4Composer with clip_share 0.5, all points,
the full score lists of the tests kept in scores.npz); then h_train_run runs with --save-model added. No file of
stage X, H or H4 is edited.
  MIX      the training seed of stage X (0);
  MIX100   the same with the seed + 100 (a repeat: how far two runs of one recipe differ).
After a finished run h5_run.json is written (variant, clip_share, seed, word shares, code hashes).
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

PLAN = "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 76"
ARM, HELD, H4_VARIANT = "front", "ALL", "MIX"
VARIANTS = {"MIX": 0, "MIX100": 100}              # variant -> added to the training seed


def run_name(variant: str, steps: int = 27658) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; one of {sorted(VARIANTS)}")
    return f"H5_{variant}_{ARM}_{HELD}_{int(steps)}"


def checked(argv) -> tuple[str, list]:
    """-> (variant, the options for h_train_run); ValueError for a refused call."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--h5-variant", required=True)
    h, rest = ap.parse_known_args(argv)
    run_name(h.h5_variant)
    for flag, want in (("--h-arm", ARM), ("--held-out", HELD)):
        if flag not in rest or rest[rest.index(flag) + 1] != want:
            raise ValueError(f"a stage-H5 run is {flag} {want}")
    for flag in ("--seed", "--save-model", "--h-people", "--h-limit", "--h4-variant"):
        if flag in rest:
            raise ValueError(f"{flag} is not an option of a stage-H5 run")
    if "--out" not in rest:
        raise ValueError("--out missing")
    return h.h5_variant, rest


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
    rest = rest + ["--save-model"] + (["--seed", str(seed)] if seed != X1_SEED else [])
    already = (out / "done.json").exists()
    X.OWN = set(X.OWN) | {"scores.npz", "h_run.json", "h5_run.json", "model.pt"}
    try:
        H4R.patch(H4_VARIANT)
    except (RefusedError, ValueError) as e:
        print(f"REFUSED: {e}")
        return 2
    rc = HT.main(rest)
    if rc == 0 and not already and (out / "done.json").exists():
        st = H4R.STATE
        if st.get("seed") != seed or st.get("clip_share") != H4R.H4.CLIP_SHARE:
            print(f"FAILED: seed {st.get('seed')} (wanted {seed}) or clip share {st.get('clip_share')}")
            return 3
        files = [ROOT / "rumooz_ml/psl_sent/h4_data.py", ROOT / "rumooz_ml/psl_sent/l_data.py",
                 ROOT / "rumooz_ml/psl_sent/h_data.py", HERE / "h_train_run.py", HERE / "h4_train_run.py",
                 HERE / "h5_train_run.py"]
        doc = dict(st, stage="H5", plan=PLAN, h5_variant=variant, held=HELD,
                   model_saved=(out / "model.pt").exists(), scores_sha256=X.sha256(out / "scores.npz"),
                   code={str(p.relative_to(ROOT)).replace("\\", "/"): X.sha256(p) for p in files})
        (out / "h5_run.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
