"""Stage Y (PSL_SENTENCE_PLAN.md, Addenda 39, 41, 42): the scores counted again from the decoded rows, apart from
scripts/psl_sent/y_score_runs.py.

    .venv\\Scripts\\python -I scripts\\analysis\\psl_sent_y_hand_check.py <psl_sent_y_runs> [<second runs folder>]

Own rules, not the scorer's: a clip is right when the FIRST of its ten stored answers is its word (the scorer uses the
stored rank); whether a word is poor or rich in a run is taken from configs/psl_sent/y_cut.json and the run's name
(cut A: half A poor; cut B: half B poor), not from the row's own "kind" field (a difference is said); every decoded
clip must be of one of the 8 test signers and of one of the 79 cut words. Prints per run the counts, per arm the plain
mean of its runs, arm minus base, the share of real2's gain, noise minus path and the paired differences.
With a second folder (the same runs made in another session) it also says, run by run, whether the counts are equal.
"""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
CUT = json.load(open(ROOT / "configs/psl_sent/y_cut.json", encoding="utf-8"))
HALF = {"A": set(CUT["half_A"]), "B": set(CUT["half_B"])}
TEST = set(CUT["test_signers"])
ARMS = ["base", "offset", "shift", "path", "warp", "all", "noise", "real2"]
NAME = re.compile(r"^Y1_([a-z0-9]+)_c([AB])_s([0-2])_(\d+)$")


def count(folder: Path) -> dict:
    out = {}
    for d in sorted(folder.iterdir()):
        m = NAME.match(d.name)
        if not (d.is_dir() and m and (d / "done.json").exists()):
            continue
        arm, cut, seed = m.group(1), m.group(2), int(m.group(3))
        poor, rich = HALF[cut], HALF["B" if cut == "A" else "A"]
        c = {"poor": [0, 0], "rich": [0, 0]}
        seen = set()
        with open(d / "decoded.jsonl", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                assert r["id"] not in seen, f"{d.name}: clip twice {r['id']}"
                seen.add(r["id"])
                assert r["person"] in TEST, f"{d.name}: {r['person']} is not a test signer"
                w = r["ref"]
                kind = "poor" if w in poor else "rich" if w in rich else None
                assert kind is not None, f"{d.name}: word {w} is in neither half"
                if r.get("kind") != kind:
                    print(f"NOTE {d.name}: row kind {r.get('kind')} but the cut says {kind} for {w}")
                c[kind][0] += 1
                c[kind][1] += int(r["top10"][0] == w)
        out[(arm, cut, seed)] = c
    return out


def pct(k: list) -> float:
    return 100.0 * k[1] / k[0]


def main() -> int:
    res = count(Path(sys.argv[1]))
    print(f"{len(res)} finished runs found in {sys.argv[1]}")
    print("\nrun | poor words | rich words")
    for (arm, cut, seed), c in sorted(res.items(), key=lambda x: (ARMS.index(x[0][0]), x[0][1], x[0][2])):
        print(f"  {arm} c{cut} s{seed} | {c['poor'][1]}/{c['poor'][0]} = {pct(c['poor']):.2f} % | "
              f"{c['rich'][1]}/{c['rich'][0]} = {pct(c['rich']):.2f} %")
    mean = {}
    for arm in ARMS:
        runs = [c for (a, _, _), c in res.items() if a == arm]
        if len(runs) == 6:
            mean[arm] = (sum(pct(c["poor"]) for c in runs) / 6, sum(pct(c["rich"]) for c in runs) / 6)
    print("\narm | runs | poor mean | rich mean | poor minus base | rich minus base | share of real2's gain")
    for arm, (p, r) in mean.items():
        line = f"  {arm} | 6 | {p:.2f} | {r:.2f}"
        if "base" in mean and arm != "base":
            dp = p - mean["base"][0]
            line += f" | {dp:+.2f} | {r - mean['base'][1]:+.2f}"
            if "real2" in mean and arm != "real2":
                line += f" | {dp / (mean['real2'][0] - mean['base'][0]):.3f}"
        print(line)
    if "noise" in mean and "path" in mean:
        print(f"\nnoise minus path, poor words: {mean['noise'][0] - mean['path'][0]:+.2f} points")
    print("\npaired differences per (cut, seed), poor words, points:")
    keys = [(c, s) for c in "AB" for s in range(3)]
    for arm in ARMS[1:]:
        if all((arm, c, s) in res and ("base", c, s) in res for c, s in keys):
            print(f"  {arm} - base: " + ", ".join(
                f"{c}_s{s} {pct(res[(arm, c, s)]['poor']) - pct(res[('base', c, s)]['poor']):+.1f}" for c, s in keys))
    if len(sys.argv) > 2:
        other = count(Path(sys.argv[2]))
        same = [k for k in res if k in other and res[k] == other[k]]
        diff = [k for k in res if k in other and res[k] != other[k]]
        print(f"\nsecond folder {sys.argv[2]}: {len(other)} runs; equal counts in {len(same)}, different in {len(diff)}")
        for k in diff:
            print(f"  {k}: first {res[k]}, second {other[k]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
