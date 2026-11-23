"""Reviewer's helpers for fake HFAD_REP grids (own code; does not import rep_stats / rep_common).

The on-disk format is train.run_one's: <stem>.json, <stem>[__<test>]__logits.npy, <stem>[__<test>]__pred.csv
(hfad = the main test set, no suffix). Hashes are my own re-implementation of extra_train.load_extra_train
(pairs_csv) / extra_tests.load_test_set.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
LM = ROOT / "data/landmarks"
ST = ROOT / "results/kaggle_alifsayali_rumooz-st-ft/results/st_grid"
ARMS = ["ctrl", "dup", "rep", "pair", "pair_t", "dup_t", "rep_t"]
SHOTS = {"ctrl": 2, "dup": 2, "rep": 2, "pair": 0, "pair_t": 0, "dup_t": 0, "rep_t": 0}
LISTS = {"dup": ("st_dup", "configs/st_dup_takes.csv", "psl_dictionary", "dictionary"),
         "rep": ("rep_train", "configs/rep_train.csv", "hfad_rep", "person205"),
         "pair": ("st_pair", "configs/st_pair.csv", "psl_dictionary", "dictionary"),
         "pair_t": ("rep_pair_t", "configs/rep_pair_t.csv", "psl_dictionary", "dictionary"),
         "dup_t": ("rep_dup_t", "configs/rep_dup_t.csv", "psl_dictionary", "dictionary"),
         "rep_t": ("rep_rep_t", "configs/rep_rep_t.csv", "hfad_rep", "person205")}
TESTS = ["hfad", "hassan", "paksign", "hfad_t", "hassan_t", "p205", "p205_cut"]
TEST_CSV = {"paksign": "configs/paksign_test.csv", "hassan": "configs/hassan_test_pairs.csv",
            "hfad_t": "configs/rep_test_hfad_t.csv", "hassan_t": "configs/rep_test_hassan_t.csv",
            "p205": "configs/rep_test_p205.csv", "p205_cut": "configs/rep_test_p205_cut.csv"}


def rows(rel):
    with open(ROOT / rel, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if (r.get("word_id") or "").strip()]


def resolve(p):
    p = p.replace("\\", "/")
    p = re.sub(r"^(data/)?landmarks/", "", p)
    return LM / p


def test_hash(rel):
    h = hashlib.sha1((ROOT / rel).read_bytes())
    for r in rows(rel):
        f = resolve(r["npz_path"])
        if f.exists():
            h.update(f"{f.name}:{f.stat().st_size};".encode())
    return h.hexdigest()[:12]


def list_hash(name, rel):
    o = hashlib.sha1(f"{name}:pairs_csv".encode())
    o.update(test_hash(rel).encode())
    return o.hexdigest()[:12]


def stem(arm, s):
    return f"{arm}__shots-{SHOTS[arm]}__seed-{s}"


def suf(t):
    return "" if t == "hfad" else f"__{t}"


def test_rows(t):
    """[(word_id, label, npz basename, start, end)] in the frozen list order."""
    if t == "hfad":
        return [(r["word_id"], r["english_label"], Path(r["hfad_path"]).name.replace(".mp4", ".npz"), "", "")
                for r in rows("configs/test_pairs_100.csv")]
    return [(r["word_id"], r["english_label"], Path(r["npz_path"].replace("\\", "/")).name, r["start_frame"],
             r["end_frame"]) for r in rows(TEST_CSV[t])]


def write_pred(path, t, trows, logits, classes):
    top = np.argsort(-logits, axis=1, kind="stable")[:, :5]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if t == "hfad":
            w.writerow(["word_id", "label", "npz", "correct_top1", "top5_pred_word_ids"])
        else:
            w.writerow(["word_id", "label", "npz", "start_frame", "end_frame", "correct_top1", "top5_pred_word_ids"])
        for (wid, lab, npz, s, e), p in zip(trows, top):
            ok = int(classes[p[0]] == wid)
            if t == "hfad":
                w.writerow([wid, lab, npz, ok, "|".join(classes[i] for i in p)])
            else:
                w.writerow([wid, lab, npz, s if s not in (None, "") else "", e if e not in (None, "") else "", ok,
                            "|".join(classes[i] for i in p)])


_XT = None


def extra_test_meta():
    global _XT
    if _XT is None:
        _XT = {t: {"n_clips": len(rows(TEST_CSV[t])), "hash": test_hash(TEST_CSV[t])} for t in TESTS[1:]}
    return _XT


def make_json(arm, s, template: dict, main_clips: list[str]):
    rec = json.loads(json.dumps(template))
    for k in ("extra_train_name", "n_train_main", "n_extra_train", "extra_train_hash"):
        rec.pop(k, None)
    rec.update(condition=arm, shots=str(SHOTS[arm]), seed=s)
    rec["spec"] = {k: v for k, v in rec["spec"].items() if k != "extra_train"}
    main = list(main_clips) if SHOTS[arm] == 2 else []
    extra = []
    if arm in LISTS:
        name, rel, source, signer = LISTS[arm]
        extra = [f"{Path(r['npz_path']).name}#1" for r in rows(rel)]
        rec.update(n_train_main=len(main), n_extra_train=len(extra), extra_train_name=name,
                   extra_train_hash=list_hash(name, rel))
        rec["spec"]["extra_train"] = {"name": name, "kind": "pairs_csv", "pairs_csv": rel, "source": source,
                                      "signer_id": signer}
    rec["train_clips"] = main + extra
    rec["n_train"] = len(rec["train_clips"])
    rec["extra_test_sets"] = extra_test_meta()
    rec["config_file"] = "/kaggle/tmp/rumooz_code/rumooz/configs/experiments/rep/rep_grid.yaml"
    return rec


def write_run(out: Path, arm, s, rec, logits_by_test: dict, skip_p205_for_rep=False):
    st = stem(arm, s)
    (out / f"{st}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    classes = rec["class_order"]
    for t in TESTS:
        lg = logits_by_test[t].astype(np.float32)
        np.save(out / f"{st}{suf(t)}__logits.npy", lg)
        write_pred(out / f"{st}{suf(t)}__pred.csv", t, test_rows(t), lg, classes)


def make_ref(grid: Path, ref: Path):
    """A Spreadthesign-style reference folder = copies of the fake grid's ctrl / dup / pair on hfad, hassan, paksign."""
    ref.mkdir(parents=True, exist_ok=True)
    for a in ("ctrl", "dup", "pair"):
        for f in grid.glob(f"{a}__shots-*"):
            if any(x in f.name for x in ("__hfad_t", "__hassan_t", "__p205")):
                continue
            shutil.copy2(f, ref / f.name)
    return ref


def align_st(st_stem, t):
    """ST grid logits for test t re-ordered to the frozen list order (they are already in list order; checked)."""
    lg = np.load(ST / f"{st_stem}{suf(t)}__logits.npy", allow_pickle=False)
    with open(ST / f"{st_stem}{suf(t)}__pred.csv", encoding="utf-8", newline="") as f:
        pr = list(csv.DictReader(f))
    want = [(w, n) for (w, _, n, _, _) in test_rows(t)]
    have = [(r["word_id"], r["npz"]) for r in pr]
    idx = {k: i for i, k in enumerate(have)}
    return lg[[idx[k] for k in want]].astype(np.float64)
