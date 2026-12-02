r"""Stage B: rebuild every input of the runs in ONE command, in order, in this one process.

    .venv\Scripts\python -I scripts\psl_sent\b_rebuild_all.py [--n-sentences 100000]

Steps (each script's main(), stop at the first failure):
  1 b_clip_index.py       data/manifests/psl_b_clip_index.csv (reads the chunk zips in place)
  2 b_vocab.py            configs/psl_sent/b_vocab.json (+ freeze gate, clip index hash)
  3 b_pack.py             kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz (+ manifest)
  4 b_crosscheck_reps.py  data/manifests/psl_b_reps_crosscheck.json (skipped with a note when the teammate's zip
                          does not open; not a failure)
  5 b_make_test_lists.py  configs/psl_sent/b_folds/*.json and configs/psl_sent/fesf_cslr_twins.csv
  6 b_sentence_pool.py    configs/psl_sent/b_pools/b_pool_seed0.json.gz, ..._seed1.json.gz, b_pairs.json
At the end it prints the counts, the freeze gate and the SHA-256 of every output, and the time of every step.
Exit code: 0 everything done and the freeze gate passed; 3 everything done but the gate NOT passed (do not train);
the failing step's code otherwise.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from rumooz_ml.psl_sent.b_data import sha256_file  # noqa: E402

OUTPUTS = ["data/manifests/psl_b_clip_index.csv", "configs/psl_sent/b_vocab.json",
           "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz", "kaggle_upload/psl_sent_b/psl_sent_b_points_v1_manifest.csv",
           "configs/psl_sent/b_folds/b_sets.json", "configs/psl_sent/b_folds/b_test2.json",
           "configs/psl_sent/b_folds/b_test5.json", "configs/psl_sent/fesf_cslr_twins.csv",
           "configs/psl_sent/b_pools/b_pool_seed0.json.gz", "configs/psl_sent/b_pools/b_pool_seed1.json.gz",
           "configs/psl_sent/b_pools/b_pairs.json"]


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"rebuild_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sentences", type=int, default=100_000)
    a = ap.parse_args(argv)
    steps = [("b_clip_index", []), ("b_vocab", []), ("b_pack", []), ("b_crosscheck_reps", []),
             ("b_make_test_lists", []), ("b_sentence_pool", ["--seeds", "0", "1", "--n", str(a.n_sentences)])]
    times = {}
    t_all = time.time()
    for name, args in steps:
        print(f"\n===== {name} {' '.join(args)}", flush=True)
        t0 = time.time()
        rc = load(name).main(args)
        times[name] = round(time.time() - t0, 1)
        if rc != 0:
            if name == "b_crosscheck_reps" and rc == 2:
                print("NOTE: cross-check skipped (teammate's zip not readable); not a failure", flush=True)
                continue
            print(f"STOPPED: {name} returned {rc} after {times[name]} s", flush=True)
            return rc
    summ = json.loads((ROOT / "data/manifests/psl_b_clip_index_summary.json").read_text(encoding="utf-8"))
    voc = json.loads((ROOT / "configs/psl_sent/b_vocab.json").read_text(encoding="utf-8"))
    t5 = json.loads((ROOT / "configs/psl_sent/b_folds/b_test5.json").read_text(encoding="utf-8"))
    t2 = json.loads((ROOT / "configs/psl_sent/b_folds/b_test2.json").read_text(encoding="utf-8"))
    print("\n===== SUMMARY")
    print("rows per source:", summ.get("rows_per_source"))
    print("dictionary videos:", summ.get("dict_videos"), "clean split:", summ.get("dict_videos_clean_split"),
          "| chunk zips:", len(summ.get("dict_sources", {}).get("chunk_zips", [])),
          "unreadable:", len(summ.get("dict_sources", {}).get("chunk_zips_unreadable", [])))
    print("psl.org.pk sentence videos:", summ.get("fesf_videos"), "clean split:", summ.get("fesf_videos_clean_split"))
    print("vocabulary tokens:", voc["n_tokens"], "| by kind:", voc.get("tokens_by_word_table_kind"))
    print("test 2 clips:", sum(len(v) for v in t2["clips"].values()), "| test 5 words:", t5["n"], "of", t5["n_wanted"],
          "(candidates", t5["candidates"], ")")
    gate = voc.get("freeze_gate", {})
    print("FREEZE GATE:", "PASSED" if gate.get("passed") else f"NOT PASSED {gate.get('label_lemmas_without_single_sign_clip')}")
    print("\nSHA-256:")
    for p in OUTPUTS:
        q = ROOT / p
        print(f"  {sha256_file(q) if q.exists() else '(missing)'}  {p}")
    print("\nseconds per step:", times, "| total", round(time.time() - t_all, 1))
    return 0 if gate.get("passed") else 3


if __name__ == "__main__":
    sys.exit(main())
