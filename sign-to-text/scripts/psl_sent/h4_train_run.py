r"""ONE run of stage H, part 4 (PSL_SENTENCE_PLAN.md, Addendum 74): a variant of the stage-H word model.

    python -I scripts/psl_sent/h4_train_run.py --h4-variant B|G1|G2|G3|S100|S200|S300|MIX \
        --h-pack <psl_sent_h_points_v1.npz> --h-arm front --part x1 --arm p0 --held-out HFAD3 --steps 27658 \
        --name H4_<variant>_front_HFAD3_27658 --out <runs>/<name> [every other option of h_train_run.py]

How: h_train_run (which wraps x_train_run) runs as always; four more names of x_train_run are wrapped for this
process (no file of stage X or H is edited):
  KComposer     -> h4_data.H4Composer with the variant's pipeline (group of points) and clip_share. Variant B and the
                   S variants: the same examples as KComposer (a unit test compares them).
  to_features   -> the variant's test pipeline (decode_tests calls it on every test clip): the same group hidden.
  clip_answer   -> unchanged answer; the full score list (one log-score per sign) is kept.
  decode_tests  -> unchanged rows; afterwards the kept score lists of the tests h4_data.SCORE_TESTS are written to
                   scores.npz (float32; ids 'test<TAB>clip id'; ref_idx; tokens). Each list's best sign must equal
                   the row's first answer, else the run fails.
S variants: --seed <base + 100 / 200 / 300> is added to the options (x_train_run's own option).
After a finished run h4_run.json is written (variant, pipeline, clip_share, seed, word shares, code hashes).
Exit codes: those of x_train_run.py; 2 for a refused call.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import h_train_run as HT  # noqa: E402
from rumooz_ml.psl_sent import h4_data as H4  # noqa: E402
from rumooz_ml.psl_sent.b_data import RefusedError  # noqa: E402
from rumooz_ml.psl_sent.x_data import X1_SEED  # noqa: E402

X = HT.X
STATE: dict = {}
KEPT: list = []


def patch(variant: str) -> None:
    pipe, share = H4.pipeline_of(variant), H4.clip_share_of(variant)
    orig_answer, orig_decode = X.clip_answer, X.decode_tests
    STATE.update(variant=variant, pipeline=pipe.describe(), clip_share=share)

    def composer(by_tok, tokens, max_len, seed, forbidden_keys=()):
        comp = H4.H4Composer(by_tok, tokens, max_len, seed, forbidden_keys=forbidden_keys, pipeline=pipe,
                             clip_share=share)
        ws = comp.word_shares()
        n = {t: len(comp.clips[t]) for t in comp.single_tokens}
        many = [t for t in comp.single_tokens if n[t] >= 8]
        STATE.update(composer="h4_data.H4Composer", seed=int(seed), words=len(n), clips=len(comp.flat),
                     words_with_8_or_more_clips=len(many),
                     example_share_of_words_with_8_or_more_clips=round(sum(ws[t] for t in many), 4),
                     example_share_of_words_with_one_clip=round(sum(ws[t] for t in n if n[t] == 1), 4))
        print("stage H4:", json.dumps(STATE), flush=True)
        return comp

    def clip_answer(scores, tokens, ref_i, closed_idx, extra_closed=None, **kw):
        KEPT.append((np.array(scores, np.float64), int(ref_i)))      # float64: the tie rule of the row's first answer
        return orig_answer(scores, tokens, ref_i, closed_idx, extra_closed, **kw)

    def decode_tests(model, a, tests, closed, tokens, device, people=None, halves=None):
        KEPT.clear()
        rows = orig_decode(model, a, tests, closed, tokens, device, people=people, halves=halves)
        todo = []
        for name, items in tests.items():                         # the order orig_decode worked in
            todo += items[:a.max_test_clips] if a.max_test_clips else items
        order = [it for pk in ("points", "extra", "k_points") for it in todo if it["pack"] == pk]
        if len(order) != len(KEPT) or len(rows) != len(KEPT):
            raise RuntimeError(f"score lists {len(KEPT)}, decoded clips {len(order)}, rows {len(rows)}")
        by_id = {(r["test"], r["id"]): r for r in rows}
        ids, mats, refs = [], [], []
        for it, (sc, ref_i) in zip(order, KEPT):
            r = by_id[(it["test"], it["id"])]
            if tokens[ref_i] != r["ref"] or tokens[int(np.argmax(sc))] != r["top10"][0]:
                raise RuntimeError(f"score list of {it['test']} {it['id']} does not belong to its row")
            if it["test"] in H4.SCORE_TESTS:
                ids.append(f"{it['test']}\t{it['id']}")
                mats.append(sc)
                refs.append(ref_i)
        out = Path(a.out)
        np.savez_compressed(out / "scores.npz", ids=np.array(ids), scores=np.stack(mats).astype(np.float32),
                            ref_idx=np.array(refs, np.int32), tokens=np.array(list(tokens)))
        STATE.update(score_clips=len(ids), score_signs=int(mats[0].shape[0]),
                     score_clips_by_test={t: sum(1 for i in ids if i.startswith(t + "\t")) for t in H4.SCORE_TESTS})
        KEPT.clear()
        return rows

    X.KComposer, X.to_features = composer, pipe.test_features
    X.clip_answer, X.decode_tests = clip_answer, decode_tests


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--h4-variant", required=True)
    h, rest = ap.parse_known_args(argv)
    try:
        H4.check_variant(h.h4_variant)
    except ValueError as e:
        print(f"REFUSED: {e}")
        return 2
    for flag, want in (("--h-arm", H4.ARM), ("--held-out", H4.HELD)):
        if flag not in rest or rest[rest.index(flag) + 1] != want:
            print(f"REFUSED: a stage-H4 run is {flag} {want}")
            return 2
    if "--seed" in rest or "--save-model" in rest or "--h-people" in rest:
        print("REFUSED: --seed, --save-model and --h-people are not options of a stage-H4 run")
        return 2
    if "--out" not in rest:
        print("REFUSED: --out missing")
        return 2
    out = Path(rest[rest.index("--out") + 1])
    seed = H4.seed_of(h.h4_variant, X1_SEED)
    if seed != X1_SEED:
        rest = rest + ["--seed", str(seed)]
    already = (out / "done.json").exists()
    X.OWN = set(X.OWN) | {"scores.npz", "h_run.json", "h4_run.json"}
    try:
        patch(h.h4_variant)
    except (RefusedError, ValueError) as e:
        print(f"REFUSED: {e}")
        return 2
    rc = HT.main(rest)
    if rc == 0 and not already and (out / "done.json").exists():
        if STATE.get("seed") != seed:
            print(f"FAILED: the run's seed {STATE.get('seed')} is not {seed}")
            return 3
        files = [ROOT / "rumooz_ml/psl_sent/h4_data.py", ROOT / "rumooz_ml/psl_sent/l_data.py",
                 ROOT / "rumooz_ml/psl_sent/h_data.py", HERE / "h_train_run.py", HERE / "h4_train_run.py"]
        doc = dict(STATE, stage="H4", plan=H4.PLAN, scores_sha256=X.sha256(out / "scores.npz"),
                   code={str(p.relative_to(ROOT)).replace("\\", "/"): X.sha256(p) for p in files})
        (out / "h4_run.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
