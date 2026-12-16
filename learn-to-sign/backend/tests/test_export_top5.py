"""evaluation/export_top5.py: rows, cut-off table and share bands from saved top-5 answers (no model)."""
from evaluation.export_top5 import bands, clip_rows, hardest_wrong, sweep

GROUPS = [{"tokens": ["father", "papa"], "show": "father"}]


def item(person, word, label):
    return {"person": person, "word": word, "label": label, "sign": f"{person}/{word}.npz", "still": f"{person}/{word}_still.npz"}


def test_hardest_wrong_skips_same_sign():
    top = [["papa", 60.0], ["mother", 30.0]]
    assert hardest_wrong(top, "father", GROUPS) == "mother"


def test_rows_sweep_and_bands():
    items = [item("p1", "water", "water"), item("p1", "milk", "milk"), item("p2", "father", "father"), item("p2", "tea", "tea")]
    cache = {
        "p1/water.npz": {"ok": True, "top": [["water", 70.0], ["milk", 20.0]]},     # right, sure
        "p1/milk.npz": {"ok": True, "top": [["water", 55.0], ["milk", 30.0]]},      # wrong, sure
        "p2/father.npz": {"ok": True, "top": [["papa", 35.0], ["mother", 30.0]]},   # right, unsure
        "p2/tea.npz": {"ok": False, "top": []},                                    # stopped
    }
    for it in items:
        cache[it["still"]] = {"ok": False, "top": []}
    rows = clip_rows(items, cache, GROUPS, 40.0)
    assert [r["verdict"] for r in rows] == ["pass", "try_again", "not_sure", "stopped"]
    assert rows[1]["hardest_wrong"] == "water" and rows[1]["hardest_wrong_verdict"] == "pass"
    assert rows[0]["hardest_wrong_verdict"] == "try_again"
    by_cut = {c["cut"]: c for c in sweep(rows, GROUPS)}
    assert (by_cut[40]["correct_pass"], by_cut[40]["wrong_pass"], by_cut[40]["not_sure"]) == (1, 1, 1)
    assert (by_cut[30]["correct_pass"], by_cut[30]["wrong_pass"]) == (2, 1)
    assert (by_cut[60]["correct_pass"], by_cut[60]["wrong_pass"]) == (1, 0)
    b = {x["band"]: x for x in bands(rows, GROUPS)}
    assert (b["20-40%"]["clips"], b["20-40%"]["first_right"]) == (1, 1)
    assert (b["40-60%"]["clips"], b["40-60%"]["first_right"]) == (1, 0)
