"""Stage Y2 (PSL_SENTENCE_PLAN.md, Addenda 49, 50): the scores counted again from the decoded rows, apart from
scripts/psl_sent/y2_score_runs.py.

    .venv\\Scripts\\python -I scripts\\analysis\\psl_sent_y2_hand_check.py big <Y2.2 runs> [<second Y2.2 runs>]
    .venv\\Scripts\\python -I scripts\\analysis\\psl_sent_y2_hand_check.py y21 <Y2.1 runs> [<second Y2.1 runs>]

Own rules, not the scorer's: a clip is right when the FIRST of its ten stored answers is its word (the scorer uses the
stored rank); top-5 = the word is among the first five stored answers.
big: which held-out clips are "one-signer words" is counted here from the training rows of the plan (the people of a
     word are counted in this file), not taken from the row's n_train_people (a difference is said). Base line:
     results/psl_sent_x_combined_gpu/X1_p0_HFAD3_27658. Prints the counts per run, arm minus base, per signer, the other
     tests, and clip by clip how many of the one-signer clips are right in both, only in the base, only in the arm.
y21: poor / rich from configs/psl_sent/y_cut.json and the run's name, as psl_sent_y_hand_check.py; round 1's base, path
     and real2 from results/kaggle_alifsayali_rumooz-psl-sent-y/psl_sent_y_runs. Prints per arm the mean of its 6 runs,
     minus base, minus path, the share of real2's gain and the paired differences.
With a second folder (the same runs made in another session) the same numbers are printed for it.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
X_BASE = ROOT / "results/psl_sent_x_combined_gpu/X1_p0_HFAD3_27658"
Y_RUNS = ROOT / "results/kaggle_alifsayali_rumooz-psl-sent-y/psl_sent_y_runs"
HFAD = ("hfad_m1", "person205", "person255")
OTHER = ("w34_test", "test5", "wlpsl", "paksign")


def rows_of(d: Path) -> list[dict]:
    with open(d / "decoded.jsonl", encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    ids = [(r.get("test"), r["id"]) for r in rows]
    assert len(ids) == len(set(ids)), f"{d.name}: a clip twice"
    return rows


def right(r: dict) -> bool:
    return r["top10"][0] == r["ref"]


def frac(rs: list, f=right) -> str:
    n = len(rs)
    k = sum(1 for r in rs if f(r))
    return f"{k}/{n} = {100.0 * k / n:.2f} %" if n else "0/0"


def pct(rs: list, f=right) -> float:
    return 100.0 * sum(1 for r in rs if f(r)) / len(rs)


# ------------------------------------------------------------------ big (Y2.2)
def one_signer_words() -> set:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))
    import y2_pack as P
    plan, _ = P.y22_plan_from_columns()
    people = defaultdict(set)
    for r in plan["train"]:
        people[r["token"]].add(r["person"])
    return {w for w, v in people.items() if len(v) == 1}


def big(folders: list[Path]) -> int:
    poor = one_signer_words()
    print(f"one-signer words counted here from the plan's training rows: {len(poor)}")

    def one(rows):
        held = [r for r in rows if r["test"] == "heldout"]
        mine = [r for r in held if r["ref"] in poor]
        theirs = [r for r in held if int(r["n_train_people"]) == 1]
        if [r["id"] for r in mine] != [r["id"] for r in theirs]:
            print("NOTE: the rows' n_train_people == 1 gives other clips than this file's count")
        return mine

    base_rows = rows_of(X_BASE)
    b1 = one(base_rows)
    print(f"base X1_p0_HFAD3_27658: one-signer words {frac(b1)}; top-5 {frac(b1, lambda r: r['ref'] in r['top10'][:5])}; "
          f"words {len({r['ref'] for r in b1})}")
    for folder in folders:
        print(f"\n== {folder}")
        for arm in ("path", "noise"):
            d = folder / f"Y2_big_{arm}_HFAD3_27658"
            if not (d / "done.json").exists():
                print(f"{arm}: missing")
                continue
            rows = rows_of(d)
            a1 = one(rows)
            assert [r["id"] for r in a1] == [r["id"] for r in b1], "other clips than the base line"
            print(f"{arm}: one-signer words {frac(a1)} ({pct(a1) - pct(b1):+.2f} points); top-5 "
                  f"{frac(a1, lambda r: r['ref'] in r['top10'][:5])} "
                  f"({pct(a1, lambda r: r['ref'] in r['top10'][:5]) - pct(b1, lambda r: r['ref'] in r['top10'][:5]):+.2f})")
            for sg in HFAD:
                x, y = [r for r in a1 if r["signer"] == sg], [r for r in b1 if r["signer"] == sg]
                print(f"   {sg}: {frac(x)} (base {frac(y)})")
            both = sum(1 for x, y in zip(a1, b1) if right(x) and right(y))
            only_b = sum(1 for x, y in zip(a1, b1) if right(y) and not right(x))
            only_a = sum(1 for x, y in zip(a1, b1) if right(x) and not right(y))
            print(f"   clip by clip: right in both {both}, only in the base {only_b}, only with made-up signers {only_a}")
            held_a = [r for r in rows if r["test"] == "heldout"]
            held_b = [r for r in base_rows if r["test"] == "heldout"]
            rich_a = [r for r in held_a if int(r["n_train_people"]) >= 8]
            rich_b = [r for r in held_b if int(r["n_train_people"]) >= 8]
            print(f"   held-out words with 8 or more training people: {frac(rich_a)} (base {frac(rich_b)})")
            for t in OTHER:
                x, y = [r for r in rows if r["test"] == t], [r for r in base_rows if r["test"] == t]
                assert [r["id"] for r in x] == [r["id"] for r in y], f"{t}: other clips than the base line"
                print(f"   {t}: {frac(x)} (base {frac(y)}; {pct(x) - pct(y):+.2f})")
    return 0


# ------------------------------------------------------------------ y21
CUT = json.load(open(ROOT / "configs/psl_sent/y_cut.json", encoding="utf-8"))
HALF = {"A": set(CUT["half_A"]), "B": set(CUT["half_B"])}
TEST = set(CUT["test_signers"])
NAME2 = re.compile(r"^Y2_([a-z0-9_]+)_c([AB])_s([0-2])_3000$")
NAME1 = re.compile(r"^Y1_(base|path|real2)_c([AB])_s([0-2])_3000$")
ARMS = ["path_s05", "path_s20", "path_q25", "path_q75", "mix", "path_noise"]


def count21(folder: Path, name_re) -> dict:
    out = {}
    for d in sorted(folder.iterdir()):
        m = name_re.match(d.name)
        if not (d.is_dir() and m and (d / "done.json").exists()):
            continue
        arm, cut, seed = m.group(1), m.group(2), int(m.group(3))
        poor, rich = HALF[cut], HALF["B" if cut == "A" else "A"]
        c = {"poor": [0, 0], "rich": [0, 0]}
        for r in rows_of(d):
            assert r["person"] in TEST, f"{d.name}: {r['person']} is not a test signer"
            kind = "poor" if r["ref"] in poor else "rich" if r["ref"] in rich else None
            assert kind is not None, f"{d.name}: word {r['ref']} is in neither half"
            c[kind][0] += 1
            c[kind][1] += int(right(r))
        out[(arm, cut, seed)] = c
    return out


def y21(folders: list[Path]) -> int:
    r1 = count21(Y_RUNS, NAME1)
    pairs = [(c, s) for c in "AB" for s in (0, 1, 2)]

    def mean(tab, arm, kind):
        v = [100.0 * tab[(arm, c, s)][kind][1] / tab[(arm, c, s)][kind][0] for c, s in pairs if (arm, c, s) in tab]
        return (sum(v) / len(v), len(v)) if v else (None, 0)

    base, path, real2 = mean(r1, "base", "poor")[0], mean(r1, "path", "poor")[0], mean(r1, "real2", "poor")[0]
    print(f"round 1 (counted session): base {base:.2f}, path {path:.2f}, real2 {real2:.2f}; rich base "
          f"{mean(r1, 'base', 'rich')[0]:.2f}")
    for folder in folders:
        tab = count21(folder, NAME2)
        print(f"\n== {folder}: {len(tab)} finished runs")
        print("arm | runs | poor mean | minus base | minus path | share of real2's gain | rich mean | rich minus base")
        for arm in ARMS:
            m, n = mean(tab, arm, "poor")
            if m is None:
                print(f"  {arm} | 0")
                continue
            rm = mean(tab, arm, "rich")[0]
            print(f"  {arm} | {n} | {m:.2f} | {m - base:+.2f} | {m - path:+.2f} | {(m - base) / (real2 - base):.3f} | "
                  f"{rm:.2f} | {rm - mean(r1, 'base', 'rich')[0]:+.2f}")
        for arm in ARMS:
            ds = []
            for c, s in pairs:
                if (arm, c, s) in tab:
                    a, p = tab[(arm, c, s)]["poor"], r1[("path", c, s)]["poor"]
                    ds.append(f"{c}_s{s} {100.0 * a[1] / a[0] - 100.0 * p[1] / p[0]:+.1f}")
            print(f"  {arm} - path: " + ", ".join(ds))
        for k in sorted(tab):
            c = tab[k]
            print(f"    {k[0]} c{k[1]} s{k[2]} | {c['poor'][1]}/{c['poor'][0]} | {c['rich'][1]}/{c['rich'][0]}")
    return 0


if __name__ == "__main__":
    part, fs = sys.argv[1], [Path(p) for p in sys.argv[2:]]
    sys.exit(big(fs) if part == "big" else y21(fs))
