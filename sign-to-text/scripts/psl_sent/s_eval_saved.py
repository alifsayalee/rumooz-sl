r"""Tests 10 and 11 (PSL_SENTENCE_PLAN.md, Addendum 21, S.3) for a SAVED model, e.g. the demo model
`D1_ALL_seed0_8N` itself (the base line of stage S), on the laptop (CPU).

    .venv\Scripts\python -I scripts\psl_sent\s_eval_saved.py \
        --model results\kaggle_alifsayali_rumooz-psl-sent-d\psl_sent_d_runs\D1_ALL_seed0_8N \
        --summary results\psl_sent\stage_s\baseline_D1_ALL_seed0_8N.json [--out <dir>]

The items are built exactly as s_train_run.py builds them (s_train_run.s_test_items: every clip of a U / X
sentence of configs/psl_sent/s_split.json, read whole, ref = its draft label) and read with the model's own sign
list (run_model as every stage decodes). Prints the numbers (s_score_runs.score_s_tests). When the model's folder
holds a decoded.jsonl with test-3 rows (stage D), the new answers are compared with the stored test-3 answers of the
same clips (CPU here against the GPU of the run). --summary writes the numbers as json (the scorer's --baseline);
--out writes s_tests_<model>.jsonl.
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
from s_score_runs import pct, score_s_tests  # noqa: E402
from s_train_run import s_test_items  # noqa: E402
from rumooz_ml.psl_sent.b_data import sha256_file  # noqa: E402
from rumooz_ml.psl_sent.s_data import S_SPLIT, read_split  # noqa: E402

PACK = "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"


@torch.no_grad()
def evaluate(model_path: Path, items: list[dict]) -> tuple[list[dict], dict]:
    model, tokens, settings = load_model(Path(model_path))
    rows = []
    for it in items:
        rows.append({"test": it["test"], "id": it["id"], "sentence": None, "group": it["group"], "ref": it["ref"],
                     "hyp": run_model(model, it["feats"], tokens, torch.device("cpu")), "n_frames": len(it["feats"])})
    del model
    res = score_s_tests(rows)
    res["model"] = {"name": settings.get("name"), "stage": settings.get("stage"), "arm": settings.get("arm"),
                    "steps": settings.get("steps"), "n_tokens": len(tokens)}
    return rows, res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a run folder holding model.pt, or a model.pt file")
    ap.add_argument("--points", default=str(ROOT / PACK))
    ap.add_argument("--split", default=str(ROOT / S_SPLIT))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--summary", default=None, help="write the numbers as json here")
    ap.add_argument("--out", default=None, help="write s_tests_<model>.jsonl here")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    mp = Path(a.model)
    mfile = mp / "model.pt" if mp.is_dir() else mp
    if not mfile.exists():
        print(f"no model.pt at {mp}")
        return 2
    doc = read_split(a.split)
    items = s_test_items(a.points, doc)
    counts = {}
    for it in items:
        counts[it["test"]] = counts.get(it["test"], 0) + 1
    print("items:", counts, flush=True)
    rows, res = evaluate(mp, items)
    name = res["model"]["name"] or (mp.name if mp.is_dir() else mp.parent.name)
    res["model_sha256"] = sha256_file(mfile)
    res["split_sha256"] = sha256_file(a.split)
    stored = (mfile.parent / "decoded.jsonl")
    if stored.exists():
        old = {}
        for line in stored.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["test"] == "test3":
                old[r["id"]] = r["hyp"]
        new = {r["id"]: r["hyp"] for r in rows}
        same = sum(1 for k in new if k in old and old[k] == new[k])
        res["same_as_stored_test3"] = {"same": same, "compared": sum(1 for k in new if k in old)}
    for t, label in (("test10", "U, unseen sentences"), ("test11", "X, twins")):
        b = res[t]
        print(f"{name} {t} ({label}): {b['clips']} clips of {b['sentences']} sentences; WER {pct(b['wer'])} "
              f"({b['sub_del_ins']} sub/del/ins of {b['label_signs']} label signs); exactly right {b['exact']} "
              f"({pct(b['exact_share'])}); signs found anywhere {b['signs_found']}/{b['label_signs']} "
              f"({pct(b['signs_found_share'])}); average answer length {b['avg_answer_len']:.2f}, label length "
              f"{b['avg_label_len']:.2f}; no answer {b['no_answer']}")
    if "same_as_stored_test3" in res:
        print(f"answers equal to the stored test-3 answers of the same clips: {res['same_as_stored_test3']}")
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        with open(Path(a.out) / f"s_tests_{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    if a.summary:
        Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(a.summary).write_text(json.dumps(dict(res, name=name), indent=1, default=str), encoding="utf-8")
        print(f"wrote {a.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
