"""FDMSE plan scorer (scripts/fdmse_stats.py) on fake fine-tuning outputs: Q1 decisions, leak refusal, freeze gate."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test_m6 import _load  # noqa: E402


# --------------------------------------------------------------------- scorer on fake scores

def _fake_ft_grid(d: Path, j2_boost: float = 0.0, leak: bool = False):
    st = _load("fdmse_stats")
    words = [r["word_id"] for r in st.rows("test_pairs_100.csv")]
    tests = {"paksign": [(r["word_id"], Path(r["npz_path"]).name) for r in st.rows("paksign_test.csv")],
             "hfad": [(r["word_id"], Path(r["hfad_path"]).stem + ".npz") for r in st.rows("test_pairs_100.csv")
                      if r.get("hfad_path")],
             "hassan": [(r["word_id"], Path(r["npz_path"]).name) for r in st.rows("hassan_test_pairs.csv")]}
    rng = np.random.default_rng(0)
    cid = {c: i for i, c in enumerate(words)}
    for cond in st.ARMS.values():
        for s in st.SEEDS:
            stem = f"{cond}__shots-2__seed-{s}"
            train = ["1273-book.npz#1"] + ([f"{tests['paksign'][0][1]}#1"] if leak and cond == "j2_C" else [])
            (d / f"{stem}.json").write_text(json.dumps({"class_order": words, "train_clips": train}))
            for t, clips in tests.items():
                lg = rng.normal(size=(len(clips), len(words))).astype(np.float32)
                for i, (w, _) in enumerate(clips):
                    lg[i, cid[w]] += 1.0 + (j2_boost if cond.startswith("j2") and t == "paksign" else 0.0)
                np.save(d / f"{stem}{st.SUFFIX[t]}__logits.npy", lg)
                with open(d / f"{stem}{st.SUFFIX[t]}__pred.csv", "w", newline="", encoding="utf-8") as f:
                    w_ = csv.writer(f)
                    w_.writerow(["word_id", "label", "npz", "correct_top1", "top5_pred_word_ids"])
                    w_.writerows([[w, "", n, 0, ""] for w, n in clips])
    return st


def test_scorer_decides_helped_unclear_and_refuses_leaks(tmp_path):
    for boost, want in ((3.0, "HELPED"), (0.0, "UNCLEAR")):
        g = tmp_path / f"g{boost}"
        g.mkdir()
        st = _fake_ft_grid(g, j2_boost=boost)
        res = st.run(g, tmp_path / f"out{boost}", None, check_freeze=False, check_repro=False)
        assert res["q1"] == want, res
        text = (tmp_path / f"out{boost}" / "FDMSE.md").read_text(encoding="utf-8")
        assert f"Decision: {want}" in text and "## Q3" in text and "## Product rule" in text
    assert res["product_j2"] is False
    g = tmp_path / "leak"
    g.mkdir()
    st = _fake_ft_grid(g, leak=True)
    with pytest.raises(AssertionError, match="own training clips"):
        st.run(g, tmp_path / "outleak", None, check_freeze=False, check_repro=False)


def test_scorer_refuses_without_addendum_2():
    st = _load("fdmse_stats")
    if "## Addendum 2" in st.PLAN.read_text(encoding="utf-8"):
        pytest.skip("Addendum 2 exists: the freeze is checked on the real scoring run")
    with pytest.raises(SystemExit, match="no Addendum 2"):
        st.check_frozen(None)
