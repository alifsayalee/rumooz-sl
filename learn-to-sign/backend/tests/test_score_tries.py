import json
import sys
from pathlib import Path

from clips import clip
from evaluation.score_tries import Try, load_tries, markdown, outcome, per_person, people_markdown, table
from scorer.points import save_npz
from scorer.recogniser import Recogniser

GROUPS = [{"show": "father", "tokens": ["father", "papa"]}]


def test_UT33_three_rates_and_the_word_rule():
    from evaluation.unseen_passes import rates, word_ok
    rows = [{"kind": "correct", "verdict": "pass"}, {"kind": "correct", "verdict": "pass"},
            {"kind": "correct", "verdict": "pass"}, {"kind": "correct", "verdict": "try_again"},
            {"kind": "wrong", "verdict": "try_again"}, {"kind": "wrong", "verdict": "pass"},
            {"kind": "non_sign", "verdict": "stopped"}]
    r = rates(rows)
    assert (r["correct_pass"], r["correct_n"]) == (3, 4)
    assert (r["wrong_pass"], r["wrong_n"]) == (1, 2)
    assert (r["non_pass"], r["non_n"]) == (0, 1)
    assert word_ok(2, 8, 10, 0, 20)
    assert not word_ok(1, 8, 10, 0, 20)          # one person is not enough
    assert not word_ok(2, 7, 10, 0, 20)          # 70% correct is under 80%
    assert not word_ok(2, 8, 10, 2, 10)          # 20% wrong-sign passes is over 5%


def test_UT30_outcome_at_cut_offs():
    t = Try("sign", "mother", "mother", True, [["mother", 55.0], ["sister", 20.0]])
    assert outcome(t, 50, GROUPS) == "pass" and outcome(t, 60, GROUPS) == "not_sure"
    assert outcome(Try("sign", "mother", "mother", False, []), 0, GROUPS) == "stopped"


def test_UT31_table_counts_false_passes_of_non_signs():
    tries = [Try("sign", "mother", "mother", True, [["mother", 70.0]]),
             Try("non_sign", "mother", "mother", True, [["mother", 45.0]]),     # scratching that looked like mother
             Try("non_sign", "milk", "milk", False, [])]                         # stopped by the checks
    rows = {r["cut"]: r for r in table(tries, GROUPS)}
    assert rows[40]["sign_pass"] == 1 and rows[40]["non_sign_false_pass"] == 1
    assert rows[50]["sign_pass"] == 1 and rows[50]["non_sign_false_pass"] == 0
    assert "| 50% | 1 (100%)" in markdown(list(rows.values()), {"mother": [1, 1]}, 40)


def test_UT32_load_tries_rescores_labelled_points(tmp_path):
    npz = save_npz(clip(), tmp_path / "a.npz")
    npz.with_suffix(".answer.json").write_text(json.dumps({"ok": True, "top": [["mother", 80.0]]}))
    lines = [{"session": "sign", "word": "mother", "target_label": "mother", "points_file": "a.npz", "person": "wania"},
             {"session": "learn", "word": "mother", "target_label": "mother", "points_file": "a.npz"}]
    (tmp_path / "tries.jsonl").write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    rec = Recogniser([sys.executable, "-I", str(Path(__file__).with_name("fake_predictor.py"))])
    rec.start()
    try:
        tries = load_tries(tmp_path, rec)
    finally:
        rec.close()
    assert len(tries) == 1 and tries[0].checks_ok and tries[0].top == [["mother", 80.0]]
    assert tries[0].person == "wania"


def test_UT37_results_per_person_with_intervals():
    tries = [Try("sign", "mother", "mother", True, [["mother", 90.0]], "wania"),
             Try("sign", "milk", "milk", True, [["rice", 90.0]], "wania"),
             Try("non_sign", "milk", "milk", True, [["milk", 70.0]], "ali"),
             Try("sign", "milk", "milk", True, [["milk", 99.0]], "ali")]
    rows = {r["person"]: r for r in per_person(tries, 60, GROUPS)}
    assert (rows["wania"]["sign_pass"], rows["wania"]["signs"]) == (1, 2)
    assert (rows["ali"]["non_sign_false_pass"], rows["ali"]["non_signs"]) == (1, 1)
    assert (rows["all"]["sign_pass"], rows["all"]["signs"]) == (2, 3)
    assert round(rows["wania"]["sign_ci"][0], 2) == 0.09                 # 1 of 2: 9-91%
    assert "| wania | 1 (50%) of 2 | 9-91% |" in people_markdown(list(rows.values()), 60)
