"""Stage Y (PSL_SENTENCE_PLAN.md, Addendum 41): a second count of the cut, the drawn signers and the clips each run
trains on and is tested on, written apart from rumooz_ml/psl_sent/y_data.py and compared with it and with
configs/psl_sent/y_cut.json. No points are read, no torch.

Run:  .venv\\Scripts\\python -I scripts\\analysis\\psl_sent_y_plan_check.py
Exit code 0 = every check agrees.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from rumooz_ml.psl_sent import y_data as Y  # noqa: E402
from rumooz_ml.psl_sent.w_data import check_w34_inputs, w34_rows  # noqa: E402,F401

CFG = ROOT / "configs/psl_sent"
E_PACK = ROOT / "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"
ARMS = ("base", "offset", "shift", "path", "warp", "all", "noise", "real2")
bad: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(("ok   " if ok else "FAIL ") + msg)
    if not ok:
        bad.append(msg)


def main() -> int:
    signers, rows, problems = check_w34_inputs(E_PACK, CFG / "d_signers.json", CFG / "d_words.csv")
    if problems:
        print("REFUSED:", problems)
        return 2
    doc = json.loads((CFG / "y_cut.json").read_text(encoding="utf-8"))
    training, test = set(signers["training"]), set(signers["test"])
    w34 = [r for r in rows if r["source"] == "w34"]
    all_keys = {r["key"] for r in rows}
    check(len(training) == 26 and len(test) == 8 and not (training & test), "26 training and 8 test signers, apart")

    # ---- the run table
    runs = Y.all_runs()
    names = [Y.run_name(*r) for r in runs]
    check(len(runs) == 48 and len(set(names)) == 48, f"48 runs with 48 different names ({len(runs)})")
    check({(r[0], r[1], int(r[2])) for r in runs} == {(a, c, s) for a in ARMS for c in "AB" for s in (0, 1, 2)}
          and all(int(r[3]) == 3000 for r in runs), "8 arms x 2 cuts x 3 seeds, 3,000 steps each")
    print("     " + " ".join(names[:9]) + " ...")

    # ---- the cut, counted here
    per_word: dict[str, set] = {}
    for r in w34:
        per_word.setdefault(r["word"], set())
        if r["person"] in training:
            per_word[r["word"]].add(r["person"])
    words = sorted(per_word)
    elig = sorted(w for w in words if 8 <= len(per_word[w]) <= 12)
    check(len(words) == 81 and len(elig) == 79 and sorted(set(words) - set(elig)) == ["j", "z"],
          f"81 words, {len(elig)} with 8 to 12 training signers, the others are j and z")
    perm = np.random.default_rng(20261207).permutation(79)
    drawn = [elig[int(i)] for i in perm]
    half = {"A": drawn[:40], "B": drawn[40:]}
    check(doc["half_A"] == half["A"] and doc["half_B"] == half["B"], "y_cut.json: half A (40) and half B (39) as drawn here")
    test_clips = [r for r in w34 if r["person"] in test]
    check(len(test_clips) == 853, f"test clips {len(test_clips)}")

    print("\n     cut seed | training clips base / real2 | poor-word clips base / real2 | test clips poor / rich / other")
    for ci, cut in enumerate("AB"):
        poor = sorted(half[cut])
        rich = sorted(half["B" if cut == "A" else "A"])
        for s in (0, 1, 2):
            rng = np.random.default_rng([20261207, ci, s])
            one, second = {}, {}
            for w in poor:
                cand = sorted(per_word[w])
                i = int(rng.integers(len(cand)))
                one[w] = cand[i]
                rest = cand[:i] + cand[i + 1:]
                second[w] = rest[int(rng.integers(len(rest)))]
            run = doc["runs"][f"{cut}_s{s}"]
            name = f"{cut} s{s}"
            check(run["poor_words"] == poor and run["rich_words"] == rich and run["one_signer"] == one
                  and run["second_signer"] == second, f"{name}: poor / rich words and the drawn signers as counted here")
            check(all(one[w] != second[w] and {one[w], second[w]} <= per_word[w] for w in poor),
                  f"{name}: two different training signers with a clip for each of the {len(poor)} poor words")
            cnt = {}
            for arm in ARMS:
                allow = {w: set(per_word[w]) for w in rich + ["j", "z"]}
                for w in poor:
                    allow[w] = {one[w]} | ({second[w]} if arm == "real2" else set())
                train = {r["key"] for r in w34 if r["person"] in allow[r["word"]]}
                plan = Y.y_plan(doc, rows, arm, cut, s)
                ok = (set(plan["train_ids"]) == train and len(plan["train_ids"]) == len(train)
                      and set(plan["forbidden"]) == all_keys - train
                      and set(plan["test_ids"]) == {r["key"] for r in test_clips}
                      and not (train & set(plan["test_ids"]))
                      and not any(r["person"] in test for r in w34 if r["key"] in train))
                kinds = {r["key"]: ("poor" if r["word"] in set(poor) else "rich" if r["word"] in set(rich) else "other")
                         for r in test_clips}
                ok = ok and plan["test_kind"] == kinds
                signers_of = {}
                for r in w34:
                    if r["key"] in train and r["word"] in set(poor):
                        signers_of.setdefault(r["word"], set()).add(r["person"])
                want = 2 if arm == "real2" else 1
                ok = ok and all(len(signers_of.get(w, ())) == want for w in poor)
                if arm in ("base", "real2"):
                    cnt[arm] = (len(train), sum(1 for r in w34 if r["key"] in train and r["word"] in set(poor)))
                    check(ok, f"{name} {arm}: training {len(train)} clips, guard, tests and kinds agree; "
                              f"{want} signer(s) per poor word")
                else:
                    base = {r["key"] for r in w34 if r["person"] in
                            ({w: set(per_word[w]) for w in rich + ['j', 'z']} | {w: {one[w]} for w in poor})[r["word"]]}
                    check(ok and train == base, f"{name} {arm}: the same real clips as base; guard and tests agree")
            tk = [("poor" if r["word"] in set(poor) else "rich" if r["word"] in set(rich) else "other") for r in test_clips]
            print(f"     {name} | {cnt['base'][0]} / {cnt['real2'][0]} | {cnt['base'][1]} / {cnt['real2'][1]} | "
                  f"{tk.count('poor')} / {tk.count('rich')} / {tk.count('other')}")
    print(f"\n{'ALL CHECKS AGREE' if not bad else str(len(bad)) + ' CHECK(S) FAILED'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
