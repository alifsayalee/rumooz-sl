"""Stage X (PSL_SENTENCE_PLAN.md, Addenda 37, 38, 40): the scores counted again from the decoded rows, apart from
scripts/psl_sent/x_score_runs.py. A clip is right when the FIRST of its ten stored answers is its word (the scorer uses
the stored rank instead); top-5 = its word among the first five.

    .venv\\Scripts\\python -I scripts\\analysis\\psl_sent_x_hand_check.py <runs folder> [<runs folder> ...]

Run folders with the same name in a later folder are not expected (said if found). Prints per run and test the counts,
the means of the three one-signer-held-out runs per arm, HFAD3 by signer and by training people, and for X.2 before /
after / difference per run and the mean over the runs found.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


def rows_of(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def cnt(rows: list[dict]) -> tuple[int, int, int]:
    return (len(rows), sum(1 for r in rows if r["top10"][0] == r["ref"]), sum(1 for r in rows if r["ref"] in r["top10"][:5]))


def pct(a: int, n: int) -> str:
    return f"{a}/{n} = {100.0 * a / n:.2f} %" if n else "-"


def by(rows: list[dict], key) -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


def main() -> int:
    runs: dict[str, Path] = {}
    for folder in sys.argv[1:]:
        for d in sorted(Path(folder).iterdir()):
            if d.is_dir() and (d / "done.json").exists() and d.name.startswith(("X1_", "X2_")):
                if d.name in runs:
                    print(f"NOTE: {d.name} found twice; the first is kept")
                    continue
                runs[d.name] = d
    print(f"{len(runs)} finished runs found")
    x1 = {n: d for n, d in runs.items() if n.startswith("X1_")}
    held: dict[str, dict[str, float]] = {}
    print("\nX.1  run | test | clips | top-1 | top-5")
    for n, d in x1.items():
        bt = by(rows_of(d / "decoded.jsonl"), lambda r: r["test"])
        for t, rows in bt.items():
            k, a, b = cnt(rows)
            print(f"  {n} | {t} | {k} | {pct(a, k)} | {pct(b, k)}")
            parts = n.split("_")
            if parts[2] not in ("ALL", "HFAD3"):
                held.setdefault(parts[1], {}).setdefault(t, []).append((100.0 * a / k, 100.0 * b / k))
        if "heldout" in bt:
            for lab, rows in sorted(by(bt["heldout"], lambda r: min(int(r["n_train_people"]), 3)).items()):
                k, a, b = cnt(rows)
                print(f"      held-out, words with {lab}{'+' if lab == 3 else ''} training people: {pct(a, k)}, top-5 {pct(b, k)}")
            if n.split("_")[2] == "HFAD3":
                for sg, rows in sorted(by(bt["heldout"], lambda r: r["signer"]).items()):
                    one = [r for r in rows if int(r["n_train_people"]) == 1]
                    k, a, b = cnt(rows)
                    k1, a1, b1 = cnt(one)
                    print(f"      {sg}: all {pct(a, k)}; 1-person words {pct(a1, k1)}, top-5 {pct(b1, k1)}")
    for arm, tt in held.items():
        for t, v in tt.items():
            if len(v) == 3:
                print(f"  mean of 3, arm {arm}, {t}: top-1 {sum(x[0] for x in v) / 3:.2f}, top-5 {sum(x[1] for x in v) / 3:.2f}")
    if all(len(held.get(a, {}).get("heldout", [])) == 3 for a in ("p0", "scratch")):
        d = sum(x[0] for x in held["p0"]["heldout"]) / 3 - sum(x[0] for x in held["scratch"]["heldout"]) / 3
        print(f"  p0 minus scratch, held-out top-1: {d:.2f} points")

    x2 = {n: d for n, d in runs.items() if n.startswith("X2_")}
    if x2:
        print("\nX.2  run | test | before top-1 | after top-1 | difference (points) | before top-5 | after top-5")
        diffs: dict[str, list] = {}
        for n, d in x2.items():
            b = by(rows_of(d / "decoded_before.jsonl"), lambda r: r["test"])
            a = by(rows_of(d / "decoded_after.jsonl"), lambda r: r["test"])
            for t in ("T1", "T2", "T3", "w34_test"):
                if [r["id"] for r in b[t]] != [r["id"] for r in a[t]]:
                    print(f"  PROBLEM {n} {t}: before and after hold different clips")
                kb, b1, b5 = cnt(b[t])
                ka, a1, a5 = cnt(a[t])
                df = 100.0 * a1 / ka - 100.0 * b1 / kb
                diffs.setdefault(t, []).append((100.0 * b1 / kb, 100.0 * a1 / ka, df, 100.0 * b5 / kb, 100.0 * a5 / ka))
                print(f"  {n} | {t} | {pct(b1, kb)} | {pct(a1, ka)} | {df:+.2f} | {pct(b5, kb)} | {pct(a5, ka)}")
        print(f"  means over the {len(x2)} runs found:")
        for t, v in diffs.items():
            m = [sum(x[i] for x in v) / len(v) for i in range(5)]
            print(f"    {t}: before {m[0]:.2f}, after {m[1]:.2f}, difference {m[2]:+.2f}; top-5 before {m[3]:.2f}, after {m[4]:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
