"""Epoch-budget selection and final-table merge of scripts/kaggle_pipeline.py (pure functions)."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from kaggle_pipeline import collect_pilot_scores, fmt_pm, merge_final, select_budgets  # noqa: E402


def test_smallest_budget_within_one_point_of_best():
    sc = {"a": {30: [0.30, 0.32], 100: [0.40, 0.42], 200: [0.405, 0.425]}}  # means 31, 41, 41.5
    r = select_budgets(sc)["a"]
    assert r["chosen"] == 100 and r["best_budget"] == 200
    assert r["best_mean_top1_pct"] == pytest.approx(41.5)
    assert r["budgets"][30]["mean_top1_pct"] == pytest.approx(31.0)
    assert r["budgets"][30]["sd_top1_pct"] == pytest.approx(math.sqrt(2))  # sample sd of 30, 32
    assert r["budgets"][30]["n_seeds"] == 2


def test_exactly_one_point_below_best_is_still_chosen():
    r = select_budgets({"a": {30: [0.40], 100: [0.41]}})["a"]
    assert r["chosen"] == 30                       # 41.0 - 40.0 == 1.0 pp -> within tolerance
    r = select_budgets({"a": {30: [0.395], 100: [0.41]}})["a"]
    assert r["chosen"] == 100                      # 1.5 pp below


def test_best_is_smallest_budget_when_it_is_best_or_tied():
    assert select_budgets({"a": {30: [0.5], 100: [0.4], 200: [0.3]}})["a"]["chosen"] == 30
    r = select_budgets({"a": {200: [0.5], 100: [0.5], 30: [0.2]}})["a"]
    assert r["best_budget"] == 100 and r["chosen"] == 100


def test_conditions_are_independent_and_tolerance_is_a_parameter():
    sc = {"a": {30: [0.2], 100: [0.5]}, "b": {30: [0.49], 100: [0.5]}}
    r = select_budgets(sc)
    assert (r["a"]["chosen"], r["b"]["chosen"]) == (100, 30)
    assert select_budgets(sc, tolerance_pp=0.5)["b"]["chosen"] == 100


def test_nan_scores_ignored_and_all_nan_raises():
    r = select_budgets({"a": {30: [float("nan"), 0.3], 100: [float("nan")], 200: [0.5]}})["a"]
    assert set(r["budgets"]) == {30, 200} and r["budgets"][30]["n_seeds"] == 1 and r["chosen"] == 200
    with pytest.raises(ValueError):
        select_budgets({"a": {30: [float("nan")]}})


def test_single_seed_sd_is_zero_and_budget_order_is_irrelevant():
    r = select_budgets({"a": {200: [0.3], 30: [0.3]}})["a"]
    assert r["chosen"] == 30 and r["budgets"][30]["sd_top1_pct"] == 0.0 and list(r["budgets"]) == [30, 200]


def test_fmt_pm():
    assert fmt_pm(0.4321, 0.0149) == "43.2 ± 1.5"
    assert fmt_pm(float("nan"), float("nan")) == "n/a" and fmt_pm(None, None) == "n/a"


def _row(c, shots, seed, t1, t5, clean=None):
    return {"condition": c, "shots": shots, "seed": seed, "top1": t1, "top5": t5, "n_test": 10,
            "top1_full": t1, "top5_full": t5, "n_test_full": 9,
            "top1_clean": clean if clean is not None else float("nan"), "top5_clean": float("nan"), "n_test_clean": 0}


def test_merge_final_orders_and_aggregates():
    rows = [_row("b", "2", 0, 0.5, 0.9), _row("a", "1", 0, 0.2, 0.4), _row("a", "1", 1, 0.4, 0.6),
            _row("b", "1", 0, 0.1, 0.2)]
    t = merge_final(rows, ["full", "clean"], ["a", "b"], ["1", "2"], {"a": 100, "b": 30})
    assert [(r["condition"], r["shots"]) for r in t] == [("a", "1"), ("b", "1"), ("b", "2")]
    a1 = t[0]
    assert a1["epochs"] == 100 and a1["n_seeds"] == 2 and a1["top1_all"] == "30.0 ± 14.1"
    assert a1["top1_all_mean_pct"] == pytest.approx(30.0) and a1["top5_full"] == "50.0 ± 14.1"
    assert a1["top1_clean"] == "n/a" and a1["top1_clean_mean_pct"] == ""   # no clean clip: no number


def test_collect_pilot_scores_reads_json_and_reports_missing(tmp_path):
    import json
    for b, v in {30: 0.2, 100: 0.3}.items():
        d = tmp_path / f"e{b}"
        d.mkdir()
        for sd in (0, 1):
            (d / f"c__shots-1__seed-{sd}.json").write_text(json.dumps({"top1": v + sd / 100}))
    sc = collect_pilot_scores(tmp_path, [30, 100], ["c"], [0, 1])
    assert sc["c"][30] == pytest.approx([0.2, 0.21]) and sc["c"][100] == pytest.approx([0.3, 0.31])
    with pytest.raises(FileNotFoundError):
        collect_pilot_scores(tmp_path, [30, 200], ["c"], [0, 1])


def test_find_selection_explicit_default_and_search(tmp_path):
    from kaggle_pipeline import find_selection
    out, kin = tmp_path / "out", tmp_path / "input"
    (kin / "ds" / "sub").mkdir(parents=True)
    out.mkdir()
    hit = kin / "ds" / "sub" / "m3_selection.json"
    hit.write_text("{}")
    assert find_selection(None, out, kin) == hit                      # searched under the input root
    (out / "m3_selection.json").write_text("{}")
    assert find_selection(None, out, kin) == out / "m3_selection.json"  # local copy wins
    assert find_selection(str(hit), out, kin) == hit                  # explicit path wins
    assert find_selection(str(hit.parent), out, kin) == hit           # a folder is accepted
    with pytest.raises(SystemExit):
        find_selection(None, tmp_path / "none", tmp_path / "empty")
