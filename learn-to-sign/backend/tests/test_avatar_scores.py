"""evaluation/avatar_scores.py: index reading, verdicts at two cut-offs and the counts table (no model, no MediaPipe)."""
from evaluation.avatar_scores import NO_MODEL, STOPPED, Word, counts, markdown, read_index, rows

GROUPS = [{"tokens": ["father", "papa"], "show": "father"}]


def test_read_index(tmp_path):
    (tmp_path / "index.csv").write_text("word,model_label,folder,how,frames\nfather,father,father,clip,80\n"
                                        "zainab,zainab,,nothing played,0\n", encoding="utf-8")
    words = read_index(tmp_path)
    assert [(w.word, w.folder, w.how) for w in words] == [("father", "father", "clip"), ("zainab", "", "nothing played")]


def test_rows_and_counts():
    words = [
        Word("father", "father", "father", "clip", True, "", 40, 80, [["papa", 70.0], ["mother", 20.0]]),   # same sign
        Word("milk", "milk", "milk", "clip", True, "", 40, 80, [["milk", 50.0], ["tea", 30.0]]),           # 40 yes, 60 no
        Word("tea", "tea", "tea", "clip", True, "", 40, 80, [["water", 65.0], ["tea", 20.0]]),             # wrong word
        Word("come", "come", "come", "clip", False, "no_motion", 10, 80, [["go", 30.0]]),                  # checks stop it
        Word("ali", "ali", "ali", "letter", True, "", 40, 90, [["a", 45.0]]),                              # spelled
        Word("zainab", "zainab", "", "nothing played"),
    ]
    table = rows(words, [40.0, 60.0], GROUPS, model=True)
    v = {r["word"]: (r["verdict_at_40"], r["verdict_at_60"]) for r in table}
    assert v["father"] == ("pass", "pass")
    assert v["milk"] == ("pass", "not_sure")
    assert v["tea"] == ("try_again", "try_again")
    assert v["come"] == (STOPPED, STOPPED)
    assert v["zainab"] == ("nothing played", "nothing played")
    assert table[2]["target_rank"] == 2
    c = counts(table, 60.0, spelled=False)
    assert c == {"words": 4, "pass": 1, "not_sure": 1, "try_again": 1, STOPPED: 1, NO_MODEL: 0, "in_top5": 3}
    assert counts(table, 60.0, spelled=True)["words"] == 1
    md = markdown(table, [40.0, 60.0], True, "note")
    assert "| 60% | word clip | 4 | 1 (25%)" in md and "zainab" in md


def test_without_model_only_checks():
    words = [Word("milk", "milk", "milk", "clip", True, "", 40, 80, [])]
    table = rows(words, [40.0], GROUPS, model=False)
    assert table[0]["verdict_at_40"] == NO_MODEL
    assert "only the framing and movement checks ran" in markdown(table, [40.0], False, "note")
