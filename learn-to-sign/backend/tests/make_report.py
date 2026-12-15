"""Collect test results and the three unseen-people numbers into results/SUMMARY.md.

    python backend/tests/make_report.py   (run from learn-to-sign/; run_tests.bat does this)
"""
import json
import re
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from pathlib import Path

LEARNING = Path(__file__).resolve().parents[2]   # learn-to-sign/ (this file is backend/tests/make_report.py)
RES = LEARNING / "results"
ID = re.compile(r"(?:^|[^A-Za-z])(UT|IT|ST)[-_ ]?(\d+)")


def junit(name):
    p = RES / name
    out = OrderedDict()
    if not p.exists():
        return out
    for tc in ET.parse(p).getroot().iter("testcase"):
        label = tc.get("name", "")
        m = ID.search(label)
        if not m:
            continue
        tid = f"{m.group(1)}-{int(m.group(2)):02d}"
        res = "FAIL" if tc.find("failure") is not None or tc.find("error") is not None else \
            "SKIP" if tc.find("skipped") is not None else "PASS"
        if label.startswith("test_"):
            title = re.sub(r"^test_(UT|IT|ST)\d+_", "", re.sub(r"\[.*\]$", "", label)).replace("_", " ")
        else:
            title = ID.sub("", label, 1).strip()
        prev = out.get(tid)
        if prev and prev[0] == "FAIL":
            res = "FAIL"
        out[tid] = (res, title)
    return out


def pct(a, b):
    return f"{a} of {b} ({100 * a / b:.1f}%)" if b else "not run"


def quality():
    p = RES / "unseen_passes.json"
    if not p.exists():
        return [dict(id="QT-01", what="Correct sign passes", value="not run", threshold=">= 80%", result="NOT RUN"),
                dict(id="QT-02", what="Wrong sign passes", value="not run", threshold="<= 5%", result="NOT RUN"),
                dict(id="QT-03", what="Non-sign passes", value="not run", threshold="<= 10%", result="NOT RUN")]
    s = json.loads(p.read_text(encoding="utf-8"))["summary"]
    rows = []

    def add(tid, what, a, b, ok, threshold):
        rows.append(dict(id=tid, what=what, value=pct(a, b), threshold=threshold, result="PASS" if ok else "FAIL"))

    add("QT-01", "Correct sign passes (people the model never saw, cutoff 40%)",
        s["correct_pass"], s["correct_n"], s["correct_ok"], ">= 80%")
    add("QT-02", "Wrong sign passes (a real sign of a different word)",
        s["wrong_pass"], s["wrong_n"], s["wrong_ok"], "<= 5%")
    add("QT-03", "Non-sign passes (the same people's first frame held still)",
        s["non_pass"], s["non_n"], s["non_ok"], "<= 10%")
    return rows


def main():
    py, web = junit("pytest_junit.xml"), junit("web_junit.xml")
    all_ = list(py.items()) + list(web.items())
    count = lambda rows, k: sum(1 for _, (r, _t) in rows if r == k)  # noqa: E731
    q = quality()
    lines = [f"# Learn-to-sign test results ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"* Unit + integration + system (Python): {count(py.items(), 'PASS')} pass, "
             f"{count(py.items(), 'FAIL')} fail, {count(py.items(), 'SKIP')} skipped",
             f"* Unit (web): {count(web.items(), 'PASS')} pass, {count(web.items(), 'FAIL')} fail, "
             f"{count(web.items(), 'SKIP')} skipped",
             f"* Unseen-people scorer: {sum(r['result'] == 'PASS' for r in q)} pass, "
             f"{sum(r['result'] == 'FAIL' for r in q)} fail",
             "",
             "| Test | Result | What |",
             "|---|---|---|"]
    order = {"UT": 0, "IT": 1, "ST": 2}
    for tid, (r, t) in sorted(all_, key=lambda x: (order.get(x[0][:2], 9), int(x[0].split("-")[1]))):
        lines.append(f"| {tid} | {r} | {t} |")
    lines += ["", "| Test | Measured | Threshold | Result |", "|---|---|---|---|"]
    for r in q:
        lines.append(f"| {r['id']} | {r['what']}: {r['value']} | {r['threshold']} | {r['result']} |")
    lines.append("")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {RES / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
