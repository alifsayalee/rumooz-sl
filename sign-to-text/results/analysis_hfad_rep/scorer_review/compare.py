"""Compare every number and verdict of indep.py's JSON with the scorer's rep_results.json.
    python -I compare.py <indep.json> <scorer_out_dir> [--show N]"""
import json, math, sys
from pathlib import Path

a = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
b = json.loads((Path(sys.argv[2]) / "rep_results.json").read_text(encoding="utf-8"))
show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 5
pairs = []  # (name, mine, scorer)


def add(name, x, y):
    pairs.append((name, x, y))


def cmp_contrast(tag, mine, sc, sets_map=None):
    for k in ("d", "se_boot", "seed_var", "se"):
        add(f"{tag}.{k}", mine[k], sc[k])
    for t, x in (mine.get("t") or {}).items():
        y = sc["t"][sets_map.get(t, t) if sets_map else t]
        for k in ("d", "se_boot", "seed_var", "se"):
            add(f"{tag}.{t}.{k}", x[k], y[k])


s1 = b["stage1"]
q1m = a["q1"]
q1s = s1["q1_contrast"]
for k in ("d", "se_boot", "seed_var", "se"):
    add(f"q1.{k}", q1m[k], q1s[k])
for lab, t in (("H", "hfad"), ("S", "hassan")):
    for k in ("d", "se_boot", "seed_var", "se"):
        add(f"q1.{t}.{k}", q1m[lab][k], q1s["t"][t][k])
for t, x in a["q2"]["levels"].items():
    y = s1["levels"][t]
    for k, ks in (("rr", "rr"), ("lo", "lo"), ("hi", "hi")):
        add(f"q2.{t}.{k}", x[k], y[ks])
    if "top1_all" in x:
        add(f"q2.{t}.top1", x["top1_all"], y["top1"])
        add(f"q2.{t}.top1_clean46", x["top1_clean46"], y["top1_clean"])
gm = {"p205-hfad_t": "recording and person (p205 - hfad_t)", "hfad_t-hfad": "extractor (hfad_t - hfad)",
      "p205_cut-p205": "rest frames (p205_cut - p205)"}
for k, x in a["q2"]["gaps"].items():
    y = s1["gaps"][gm[k]]
    for kk in ("d", "se_boot", "seed_var", "se"):
        add(f"q2gap.{k}.{kk}", x[kk], y[kk] if kk in y else y["t"]["gap"][kk])
pw = {r["word_id"]: r["mean_rr"] for r in s1["per_word_p205"]}
for w, v in a["q2"]["p205_mean_rr"].items():
    add(f"p205word.{w}.mean_rr", v, pw[w])
cmp_contrast("q3", a["q3"], b["q3_contrast"])
cmp_contrast("q5", a["q5"], b["q5_contrast"])
for t, x in a["q4"]["t"].items():
    for k in ("d", "se_boot", "seed_var", "se"):
        add(f"q4.{t}.{k}", x[k], b["q4_table"]["t"][t][k])
for g, key in (("tasks", "q4_tasks_group"), ("old", "q4_old_group")):
    for k in ("d", "se_boot", "seed_var", "se"):
        add(f"q4.{g}.{k}", a["q4"][g][k], b[key][k])
for t, x in a["harm_top1"].items():
    for k in ("d", "se"):
        add(f"harm.{t}.{k}", x[k], b["harm_top1"][t][k])
cmp_contrast("rep-ctrl", a["rep_minus_ctrl"], b["rep_minus_ctrl"])
for p, v in a["q3_per_person"].items():
    add(f"person.{p}", v, b["per_person"][p]["q3"])
for k, v in a["splits"].items():
    key, t = k.split("/")
    if t == "hfad":
        continue
    sk = f"{key} q3"
    if sk in b["splits"]:
        add(f"split.{k}", v, b["splits"][sk][t])
    else:
        add(f"split.{k} (absent in scorer)", v, float("nan"))
for k, v in a["levels"].items():
    arm, t, m = k.split("/")
    sk = f"{t} {m}" if m != "top1_clean" else f"{t} top1 clean"
    y = b["levels"][arm].get(sk)
    add(f"level.{k}", v, float("nan") if y is None else y)

verd = [("Q1", a["q1"]["verdict"].replace("it gains", "the Tasks extractor gains accuracy"), s1["q1"]),
        ("Q3", a["q3"]["verdict"], b["q3"]), ("Q5", a["q5"]["verdict"], b["q5"]),
        ("Q4 tasks", a["q4"]["tasks_helps_tasks"], b["q4_helps_tasks"]), ("Q4 old", a["q4"]["tasks_costs_old"], b["q4_costs_old"]),
        ("harm hassan", a["harm_top1"]["hassan"]["harm"], b["harm_top1"]["hassan"]["harm"]),
        ("harm paksign", a["harm_top1"]["paksign"]["harm"], b["harm_top1"]["paksign"]["harm"]),
        ("role", a["role"], b["role"]), ("ties", a["ties"], b["ties"]["ties"])]
worst, bad = 0.0, []
for n, x, y in pairs:
    if (x is None or (isinstance(x, float) and math.isnan(x))) and (y is None or (isinstance(y, float) and math.isnan(y))):
        continue
    if x is None or y is None or (isinstance(x, float) and math.isnan(x)) or (isinstance(y, float) and math.isnan(y)):
        bad.append((n, x, y, float("inf")))
        continue
    dd = abs(x - y)
    worst = max(worst, dd)
    bad.append((n, x, y, dd))
bad.sort(key=lambda r: -r[3])
print(f"compared {len(pairs)} numbers; max |diff| {worst:.3g}")
for r in bad[:show]:
    print("  ", r)
vm = [v for v in verd if v[1] != v[2]]
print("verdicts:", "; ".join(f"{n}={x}" for n, x, y in verd))
print("VERDICT MISMATCHES:", vm if vm else "none")
summary = {"n": len(pairs), "max_abs_diff": worst, "top": bad[:show], "verdicts": verd, "mismatches": vm}
Path(sys.argv[2], "compare_ddof1.json" if "ddof1" in sys.argv[1] else "compare.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
