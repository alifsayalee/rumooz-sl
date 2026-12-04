r"""Tests 3, 7, 8 and 9 (PSL_SENTENCE_PLAN.md, Addenda 15 and 16) for SAVED models, e.g. the stage-C demo model
`C1_ALL_seed0` (the base line of D.6), which has the OLD sign list (no w34: outputs: it can be right only on the
words whose output is shared with the dictionary; its numbers are given on those and on all).

    .venv\Scripts\python -I scripts\psl_sent\d_eval_saved.py --runs results\kaggle_alifsayali_rumooz-psl-sent-c\psl_sent_c_runs \
        --models C1_ALL_seed0 [--summary <json>] [--out <dir>]

Per model (one at a time, CPU): the items are built exactly as d_train_run.py builds them (test 3: every
psl.org.pk sentence clip of the stage-B pack; tests 7, 8, 9 from the extra pack: d_train_run.d_test_items) and read
with the model's own sign list. Prints the numbers (d_score_runs.score_d_tests). When the run folder holds a
decoded.jsonl with test-3 rows, the new test-3 answers are compared with the stored ones (same clips, CPU here
against the GPU of the run). --summary writes the numbers as json (the scorer's --baseline); --out writes
d_tests_<model>.jsonl.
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

import torch  # noqa: E402

from b_predict import load_model  # noqa: E402
from c_train_run import run_model  # noqa: E402
from d_score_runs import pct, score_d_tests  # noqa: E402
from d_train_run import d_test_items, test3_items  # noqa: E402
from rumooz_ml.psl_sent.d_data import D_SIGNERS, D_WORDS, EXTRA_PACK, read_signers, read_words  # noqa: E402

PACK = "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"


@torch.no_grad()
def evaluate(model_dir: Path, items: list[dict]) -> tuple[list[dict], dict]:
    model, tokens, settings = load_model(Path(model_dir))
    tok = set(tokens)
    rows = []
    for it in items:
        rows.append({"test": it["test"], "id": it["id"], "group": it.get("word", it.get("group")), "ref": it["ref"],
                     "hyp": run_model(model, it["feats"], tokens, torch.device("cpu")), "n_frames": len(it["feats"]),
                     "signer": it.get("signer"), "word_kind": it.get("word_kind")})
    del model
    res = score_d_tests(rows)
    t7 = [r for r in rows if r["test"] == "test7"]
    res["test7"]["words_whose_output_is_in_this_sign_list"] = len({r["group"] for r in t7 if r["ref"][0] in tok})
    res["model"] = {"arm": settings.get("arm"), "set": settings.get("set"), "steps": settings.get("steps"),
                    "n_tokens": len(tokens), "has_w34_outputs": any(t.startswith("w34:") for t in tokens)}
    return rows, res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder with one sub-folder per run (each holding model.pt)")
    ap.add_argument("--models", required=True, help="comma-separated run names, e.g. C1_ALL_seed0")
    ap.add_argument("--points", default=str(ROOT / PACK))
    ap.add_argument("--extra", default=str(ROOT / EXTRA_PACK))
    ap.add_argument("--words", default=str(ROOT / D_WORDS))
    ap.add_argument("--signers", default=str(ROOT / D_SIGNERS))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--summary", default=None, help="write the numbers of the (last) model as json here")
    ap.add_argument("--out", default=None, help="write d_tests_<model>.jsonl here")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    items = test3_items(a.points) + d_test_items(a.extra, read_words(a.words), read_signers(a.signers))
    counts = {}
    for it in items:
        counts[it["test"]] = counts.get(it["test"], 0) + 1
    print("items:", counts, flush=True)
    for name in [m.strip() for m in a.models.split(",") if m.strip()]:
        d = Path(a.runs) / name
        if not (d / "model.pt").exists():
            print(f"{name}: no model.pt in {d}")
            return 2
        rows, res = evaluate(d, items)
        stored = d / "decoded.jsonl"
        if stored.exists():
            old = {}
            for line in stored.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r["test"] == "test3":
                    old[r["id"]] = r["hyp"]
            new = {r["id"]: r["hyp"] for r in rows if r["test"] == "test3"}
            same = sum(1 for k in new if k in old and old[k] == new[k])
            res["test3_same_as_stored"] = {"same": same, "compared": sum(1 for k in new if k in old),
                                          "stored_rows": len(old)}
        t7, t8, t9, t3 = res["test7"], res["test8"], res["test9"], res.get("test3", {})
        print(f"{name} ({res['model']['n_tokens']} outputs, w34: outputs {res['model']['has_w34_outputs']}):")
        print(f"  test 7: all {pct(t7['all']['share'])} ({t7['all']['exact']}/{t7['all']['clips']}), shared-output "
              f"words {pct(t7['shared']['share'])} ({t7['shared']['exact']}/{t7['shared']['clips']}), own-output words "
              f"{pct(t7['own']['share'])} ({t7['own']['exact']}/{t7['own']['clips']}); no answer {t7['all']['no_answer']}")
        print(f"  test 8: {pct(t8['share'])} ({t8['exact']}/{t8['clips']}); no answer {t8['no_answer']}")
        print(f"  test 9: WER {pct(t9['wer'])} ({t9['sub_del_ins']} sub/del/ins of {t9['ref_words']} words); exactly "
              f"right {t9['exact']}/{t9['sequences']} = {pct(t9['exact_share'])}")
        if t3:
            sp = t3["word_spotting"]["all"]
            print(f"  test 3: {t3['clips']} clips; WER against the label {pct(t3['wer_against_label'])} "
                  f"({t3['clips_with_label']} clips with a label, {t3['exact_against_label']} exact); word spotting "
                  f"recall {pct(sp['recall'])} / precision {pct(sp['precision'])}; stored answers equal: "
                  f"{res.get('test3_same_as_stored')}")
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            with open(Path(a.out) / f"d_tests_{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        if a.summary:
            Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
            Path(a.summary).write_text(json.dumps(dict(res, name=name), indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
