import json
import sys
from pathlib import Path

from clips import clip
from evaluation.score_tries import Try, load_tries, markdown, outcome, table
from scorer.points import save_npz
from scorer.recogniser import Recogniser

GROUPS = [{"show": "father", "tokens": ["father", "papa"]}]


def test_outcome_at_cut_offs():
    t = Try("sign", "mother", "mother", True, [["mother", 55.0], ["sister", 20.0]])
    assert outcome(t, 50, GROUPS) == "pass" and outcome(t, 60, GROUPS) == "not_sure"
    assert outcome(Try("sign", "mother", "mother", False, []), 0, GROUPS) == "stopped"


def test_table_counts_false_passes_of_non_signs():
    tries = [Try("sign", "mother", "mother", True, [["mother", 70.0]]),
             Try("non_sign", "mother", "mother", True, [["mother", 45.0]]),     # scratching that looked like mother
             Try("non_sign", "milk", "milk", False, [])]                         # stopped by the checks
    rows = {r["cut"]: r for r in table(tries, GROUPS)}
    assert rows[40]["sign_pass"] == 1 and rows[40]["non_sign_false_pass"] == 1
    assert rows[50]["sign_pass"] == 1 and rows[50]["non_sign_false_pass"] == 0
    assert "| 50% | 1 (100%)" in markdown(list(rows.values()), {"mother": [1, 1]}, 40)


def test_load_tries_rescores_labelled_points(tmp_path):
    npz = save_npz(clip(), tmp_path / "a.npz")
    npz.with_suffix(".answer.json").write_text(json.dumps({"ok": True, "top": [["mother", 80.0]]}))
    lines = [{"session": "sign", "word": "mother", "target_label": "mother", "points_file": "a.npz"},
             {"session": "learn", "word": "mother", "target_label": "mother", "points_file": "a.npz"}]
    (tmp_path / "tries.jsonl").write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    rec = Recogniser([sys.executable, "-I", str(Path(__file__).with_name("fake_predictor.py"))])
    rec.start()
    try:
        tries = load_tries(tmp_path, rec)
    finally:
        rec.close()
    assert len(tries) == 1 and tries[0].checks_ok and tries[0].top == [["mother", 80.0]]
