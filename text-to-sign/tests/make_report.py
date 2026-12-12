"""
Collects every test result into tests/results/SUMMARY.md (+ summary.json):
  frontend_junit.xml (node --test), backend_junit.xml (pytest), library_metrics_*.json, coverage.json,
  system_results.json. Quality tests QT-01..QT-08 are checked here against their pass thresholds.
Run by run_tests.bat / run_tests.sh; can be run on its own:  python tests/make_report.py
"""
import json
import re
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
ID = re.compile(r"(?:^|[^A-Za-z])(UT|IT|ST)[-_ ]?(\d+)")


def load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def junit(name):
    """test id -> (result, title)"""
    p = RES / name
    out = OrderedDict()
    if not p.exists():
        return out
    for tc in ET.parse(p).getroot().iter("testcase"):
        label = tc.get("name", "")
        m = ID.search(label)
        if not m:
            continue
        tid = f"{m.group(1)}-{m.group(2)}"
        res = "FAIL" if tc.find("failure") is not None or tc.find("error") is not None else \
              "SKIP" if tc.find("skipped") is not None else "PASS"
        title = re.sub(r"^test_(UT|IT|ST)\d+_", "", re.sub(r"\[.*\]$", "", label)).replace("_", " ") if label.startswith("test_") else ID.sub("", label, 1).strip()
        prev = out.get(tid)
        if prev and (prev[0] == "FAIL" or res == "PASS"):
            res = prev[0] if prev[0] == "FAIL" else res
        out[tid] = (res, title)
    return out


def qt():
    """quality / performance tests: measured value vs threshold"""
    j = load("library_metrics_clips_v4.json") or {}
    m = load("library_metrics_clips_v4_miko.json") or {}
    cov = load("coverage.json") or {}
    sysr = load("system_results.json") or {}
    js, ms = j.get("summary"), m.get("summary")
    st06 = next((r for r in sysr.get("results", []) if r["id"] == "ST-06"), None)
    rows = []

    def add(tid, req, what, value, ok, threshold):
        rows.append(dict(id=tid, requirements=req, what=what, value=value, threshold=threshold,
                         result="NOT RUN" if ok is None else "PASS" if ok else "FAIL"))

    sp, pp, hp = cov.get("sentences_psl"), cov.get("paragraphs_psl_hfad"), cov.get("sentences_psl_hfad")
    add("QT-01", "NFR-01", "Words signed as whole signs (47 everyday sentences, psl.org.pk only)",
        sp and f"{sp['signedPct']}%", sp and sp["signedPct"] >= 75, ">= 75%")
    add("QT-01b", "NFR-01", "Same, psl.org.pk + HFAD / 10 everyday paragraphs (document reader)",
        hp and pp and f"{hp['signedPct']}% / {pp['signedPct']}%", hp and pp and min(hp["signedPct"], pp["signedPct"]) >= 75, ">= 75%")
    for tag, s in (("Jensen", js), ("Miko", ms)):
        if not s:
            continue
        add("QT-02" if tag == "Jensen" else "QT-02m", "NFR-02", f"{tag}: bone steps > 45 deg in one frame (all {s['clips']} clips)",
            f"{s['glitch_step_pct']}% of steps; {100 - 100 * s['clips_with_any_glitch'] / s['clips']:.1f}% of clips glitch-free",
            s["glitch_step_pct"] <= 0.1 and s["clips_with_any_glitch"] / s["clips"] <= 0.10, "<= 0.1% of steps and >= 90% clips glitch-free")
        add("QT-03" if tag == "Jensen" else "QT-03m", "NFR-03", f"{tag}: finger poses outside the human joint range",
            f"{s['finger_out_of_range_pct']}% of {s['finger_frames']:,} finger-frames", s["finger_out_of_range_pct"] == 0, "0%")
        add("QT-04" if tag == "Jensen" else "QT-04m", "NFR-04", f"{tag}: clips where the hands pass > 1 cm into each other "
            f"(random {s['overlap_clips_checked']}, seed {s['overlap_seed']})",
            f"{s['overlap_clips_over_1cm_pct']}% (worst {s['overlap_worst_cm']} cm)", s["overlap_clips_over_1cm_pct"] <= 20, "<= 20% of clips")
    if js:
        add("QT-05", "NFR-05", "Complete signs: the two repetitions agree in length (+-25%) / a whole repetition is kept",
            f"{js['repetitions_similar_pct']}% / {js['kept_whole_repetition_pct']}%",
            js["repetitions_similar_pct"] >= 95 and js["kept_whole_repetition_pct"] == 100, ">= 95% / 100%")
        add("QT-07", "NFR-07", "Download for a 10-sign sentence (95th-percentile clip size x 10)",
            f"{js['clip_kb_p95'] * 10 / 1024:.2f} MB (median clip {js['clip_kb_median']} KB)", js["clip_kb_p95"] * 10 <= 2048, "<= 2 MB")
    add("QT-06", "NFR-06", "Time from pressing Sign to the avatar moving (10 new sentences)",
        st06 and st06.get("median_ms") is not None and f"median {st06['median_ms']} ms, max {st06['max_ms']} ms",
        None if not st06 else st06["result"] == "PASS", "median <= 1.5 s (proposal), target 0.8 s")
    return rows


def main():
    fe, be = junit("frontend_junit.xml"), junit("backend_junit.xml")
    sysr = load("system_results.json") or {"results": []}
    st = OrderedDict((r["id"], (r["result"], r["title"])) for r in sysr["results"])
    q = qt()
    all_ = list(fe.items()) + list(be.items()) + list(st.items())
    count = lambda rows, k: sum(1 for _, (r, _t) in rows if r == k)  # noqa: E731
    qp = sum(r["result"] == "PASS" for r in q)
    lines = [f"# Text-to-sign test results ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"* Unit + integration (frontend): {count(fe.items(), 'PASS')} pass, {count(fe.items(), 'FAIL')} fail, {count(fe.items(), 'SKIP')} skipped",
             f"* Unit + integration (backend): {count(be.items(), 'PASS')} pass, {count(be.items(), 'FAIL')} fail, {count(be.items(), 'SKIP')} skipped",
             f"* System (browser): {count(st.items(), 'PASS')} pass, {count(st.items(), 'FAIL')} fail" + ("" if st else " (not run: add --system)"),
             f"* Quality / performance: {qp} pass, {sum(r['result'] == 'FAIL' for r in q)} fail", "",
             "| Test | Result | What |", "|---|---|---|"]
    for tid, (r, t) in sorted(all_, key=lambda x: (x[0][:2] != "UT", x[0][:2] != "IT", x[0][:2], int(x[0][3:]))):
        lines.append(f"| {tid} | {r} | {t} |")
    lines += ["", "| Test | Req. | Measured | Threshold | Result |", "|---|---|---|---|---|"]
    for r in q:
        lines.append(f"| {r['id']} | {r['requirements']} | {r['what']}: {r['value']} | {r['threshold']} | {r['result']} |")
    (RES / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RES / "summary.json").write_text(json.dumps({"generated": time.strftime("%Y-%m-%d %H:%M"),
        "tests": {k: {"result": r, "title": t} for k, (r, t) in all_}, "quality": q}, indent=1), encoding="utf-8")
    print("\n".join(lines[:7]))
    print(f"-> {RES / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
