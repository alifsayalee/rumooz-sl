"""Stage X (PSL_SENTENCE_PLAN.md, Addendum 37): a second count of which clips each run trains on and is tested on,
written apart from rumooz_ml/psl_sent/x_data.py and compared with it. No points are read, no torch.

The guards of stages B and D (frozen) give the clips that the sentence model D1_ALL may not read; everything else
here is counted from the pack columns, d_signers.json, k_splits.json and x_halves.json with this file's own rules.

Run:  .venv\\Scripts\\python -I scripts\\analysis\\psl_sent_x_plan_check.py
Exit code 0 = every check agrees.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from rumooz_ml.psl_sent import x_data as X  # noqa: E402
from rumooz_ml.psl_sent.b_data import forbidden_for_run, pack_columns, read_cslr, read_folds  # noqa: E402
from rumooz_ml.psl_sent.c_compose import ALL as C_ALL, sets_with_all  # noqa: E402
from rumooz_ml.psl_sent.d_data import extra_forbidden, signer_id  # noqa: E402
from rumooz_ml.psl_sent.w_data import check_w34_inputs  # noqa: E402

CFG = ROOT / "configs/psl_sent"
B_PACK = ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
E_PACK = ROOT / "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"
HFAD = ("hfad_m1", "person205", "person255")
bad: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(("ok   " if ok else "FAIL ") + msg)
    if not ok:
        bad.append(msg)


def main() -> int:
    tokens = json.loads((CFG / "d_vocab.json").read_text(encoding="utf-8"))["tokens"]
    tok = set(tokens)
    signers, wrows, problems = check_w34_inputs(E_PACK, CFG / "d_signers.json", CFG / "d_words.csv")
    if problems:
        print("REFUSED:", problems)
        return 2
    erows = [{k: v for k, v in r.items() if k not in ("word", "person")} for r in wrows]
    sets, t2, t5 = read_folds(CFG / "b_folds")
    sets = sets_with_all(sets, {n: s.tokens for n, s in read_cslr(ROOT).items()})
    bcols = pack_columns(B_PACK)
    d_why = forbidden_for_run(bcols, "B1", C_ALL, sets, t2, t5)
    ewhy = extra_forbidden(erows, signers)
    sp = json.loads((CFG / "k_splits.json").read_text(encoding="utf-8"))
    halves = json.loads((CFG / "x_halves.json").read_text(encoding="utf-8"))

    # ---- the run list
    runs = X.all_runs()
    names = [X.run_name(*r) for r in runs]
    check(len(runs) == 18 and len(set(names)) == 18, f"18 runs with 18 different names ({len(runs)})")
    check(sum(r[0] == "x2" for r in runs) == 10 and sum(r[0] == "x1" for r in runs) == 8, "10 X.2 runs + 8 X.1 runs")
    check([n for r, n in zip(runs, names) if X.saves_model(r[0], r[1], r[2])] == ["X1_p0_ALL_27658"],
          "only X1_p0_ALL_27658 saves its model")
    print("     " + " ".join(names))

    # ---- own single-sign clips, counted here
    rows = list(zip(map(str, bcols["key"]), map(str, bcols["source"]), map(str, bcols["lemma"]),
                    map(str, bcols["signer"])))
    test_signers = {signer_id(p) for p in signers["test"]}
    mine = {}                                           # key -> (source, token, signer)
    for k, s, lem, sg in rows:
        if s in ("dict", "hfad") and lem in tok and k not in d_why:
            mine[k] = (s, lem, sg)
    n_w34 = 0
    for r in erows:
        if r["source"] == "w34" and r["signer"] not in test_signers:
            mine[r["key"]] = ("w34", r["lemma"], r["signer"])
            n_w34 += 1
    own = X.own_word_clips(bcols, erows, d_why, ewhy, tokens)
    check({r["key"] for r in own} == set(mine) and len(own) == len(mine),
          f"own single-sign clips: {len(mine)} here, {len(own)} in x_data; W34 training clips {n_w34}")
    check(all(mine[r["key"]][1] == r["token"] for r in own), "every own clip has the same word in both counts")
    pak_keys = set(sp["clips"])
    check(not (set(mine) & pak_keys), "no PakSign clip among the own clips")
    t5_ids = {it["clip_id"] for it in t5["items"]}
    check(not (set(mine) & t5_ids), f"none of the {len(t5_ids)} test-5 clips among the own clips")
    w34_test = {r["key"] for r in erows if r["source"] == "w34" and r["signer"] in test_signers}
    wlpsl = {r["key"] for r in erows if r["source"] == "wlpsl"}
    check(len(w34_test) == 853 and not (set(mine) & (w34_test | wlpsl)),
          f"W34 test clips {len(w34_test)}, WLPSL clips {len(wlpsl)}: none among the own clips")

    # ---- X.1
    print("\nX.1  held out | training clips | words | held-out test clips | words | words by training people 0/1/2/3+")
    for held in ("ALL", "HFAD3") + HFAD:
        hs = {"ALL": (), "HFAD3": HFAD}.get(held, (held,))
        out_keys = {k for k, s, lem, sg in rows if sg in hs or k.split("/")[0] in hs}
        train = {k: v for k, v in mine.items() if k not in out_keys and v[2] not in hs}
        plan = X.x1_plan(own, bcols, d_why, ewhy, held)
        pk = {r["key"] for r in plan["train"]}
        check(pk == set(train), f"{held}: training clips {len(train)} here = {len(pk)} in x_data")
        check(out_keys <= set(plan["forbidden_points"]),
              f"{held}: all {len(out_keys)} clips of the held-out signer are refused by the pack guard")
        check(not (pk & set(plan["forbidden_points"])) and not (pk & set(plan["forbidden_extra"])),
              f"{held}: no training clip is a refused clip")
        allowed = {k for k, *_ in rows} - set(plan["forbidden_points"])
        check(allowed == {k for k in pk if mine[k][0] != "w34"},
              f"{held}: the stage-B pack lets through exactly the {len(allowed)} training clips")
        tests = X.x1_tests(bcols, erows, signers, t5, sp, tokens, held)
        test_ids = {it["id"] for items in tests.values() for it in items}
        check(not (test_ids & set(train)), f"{held}: no test clip ({len(test_ids)}) is a training clip")
        check({it["id"] for it in tests["w34_test"]} == w34_test and {it["id"] for it in tests["test5"]} == t5_ids,
              f"{held}: the W34 test and test 5 are the full sets")
        pak_in = {k for k, c in sp["clips"].items() if c["token"] in tok}
        check({it["id"] for it in tests["paksign"]} == pak_in, f"{held}: PakSign test = the {len(pak_in)} clips in the list")
        if held == "ALL":
            check("heldout" not in tests, "ALL: no held-out test")
            print(f"     ALL | {len(train)} | {len({v[1] for v in train.values()})} | - | - | -")
            continue
        ho = [(k, lem) for k, s, lem, sg in rows if s == "hfad" and sg in hs and lem in tok]
        check({it["id"] for it in tests["heldout"]} == {k for k, _ in ho} and
              all(it["ref"] == dict(ho)[it["id"]] for it in tests["heldout"]),
              f"{held}: held-out test = the signer's {len(ho)} word clips with the same words")
        ppl: dict[str, set] = {}
        for k, (s, lem, sg) in train.items():
            ppl.setdefault(lem, set()).add((s == "w34", sg))
        words = {lem for _, lem in ho}
        bins = [sum(1 for w in words if len(ppl.get(w, ())) == n) for n in (0, 1, 2)]
        bins.append(sum(1 for w in words if len(ppl.get(w, ())) >= 3))
        check(all(len(ppl.get(w, ())) == plan["people"].get(w, 0) for w in words),
              f"{held}: training people per test word agree")
        print(f"     {held} | {len(train)} | {len({v[1] for v in train.values()})} | {len(ho)} | {len(words)} | "
              f"{bins[0]} / {bins[1]} / {bins[2]} / {bins[3]}")

    # ---- X.2
    A, B = list(halves["A"]), list(halves["B"])
    pw = sorted({c["token"] for c in sp["clips"].values() if c["token"] in tok})
    check(len(pw) == 44 and len(A) == 22 and len(B) == 22 and not (set(A) & set(B)) and set(A) | set(B) == set(pw),
          "x_halves.json: 22 + 22 words, apart, together the 44 PakSign words of the sign list")
    a2, b2 = X.draw_halves(pw)
    check(a2 == A and b2 == B, "x_halves.json is what the seed 20261206 draws")
    print("\nX.2  run | PakSign training clips (words, signers) | T1 | T2 | T3")
    for fold in ("P1", "P2", "P3", "P4", "P5"):
        for half, tr_words, ot_words in (("A", set(A), set(B)), ("B", set(B), set(A))):
            ptrain = {k for k, c in sp["clips"].items() if c["signer"] != fold and c["token"] in tr_words}
            t1 = {k for k, c in sp["clips"].items() if c["signer"] == fold and c["token"] in tr_words}
            t2_ = {k for k, c in sp["clips"].items() if c["signer"] == fold and c["token"] in ot_words}
            t3 = {k for k, c in sp["clips"].items() if c["signer"] != fold and c["token"] in ot_words}
            plan = X.x2_plan(own, sp, halves, fold, half)
            tests = X.x2_tests(sp, erows, signers, halves, fold, half)
            name = f"{fold} {half}"
            check(set(plan["pak_train"]) == ptrain and {r["key"] for r in plan["train"]} == set(mine),
                  f"{name}: PakSign training clips {len(ptrain)} and the own clips agree")
            check(set(sp["clips"]) - set(plan["forbidden_paksign"]) == ptrain,
                  f"{name}: the PakSign pack lets through exactly the training clips")
            check({it["id"] for it in tests["T1"]} == t1 and {it["id"] for it in tests["T2"]} == t2_
                  and {it["id"] for it in tests["T3"]} == t3 and {it["id"] for it in tests["w34_test"]} == w34_test,
                  f"{name}: T1, T2, T3 and the W34 test agree")
            check(not (ptrain & (t1 | t2_ | t3)) and not ((t1 | t2_ | t3 | w34_test) & set(mine)),
                  f"{name}: no test clip is a training clip")
            check(all(sp["clips"][k]["signer"] != fold and sp["clips"][k]["token"] not in ot_words for k in ptrain),
                  f"{name}: no training clip of signer {fold} or of the other half")
            sg = sorted({sp["clips"][k]["signer"] for k in ptrain})
            print(f"     {name} | {len(ptrain)} ({len({sp['clips'][k]['token'] for k in ptrain})} words, "
                  f"{len(sg)} signers) | {len(t1)} | {len(t2_)} | {len(t3)}")
    print(f"\n{'ALL CHECKS AGREE' if not bad else str(len(bad)) + ' CHECK(S) FAILED'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
