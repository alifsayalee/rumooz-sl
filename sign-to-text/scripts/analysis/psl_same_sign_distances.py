"""How far apart are the landmarks of the SAME word signed by two people, against two DIFFERENT words?
(Ali, 6 Dec 2026: "a word that is signed the same by two different signers -- how much does it normally differ in
landmarks vs one signed by HFAD".) Analysis only, no training, no torch. Same distance as psl_same_sign_check.py
(time-warped, arms in shoulder widths + hand shapes, plain or mirrored).

    .venv\\Scripts\\python -I scripts\\analysis\\psl_same_sign_distances.py

Part 1, the 375 words only the dictionary signer signed in training: HFAD-HFAD and HFAD-dictionary.
Part 2, the words that many people of the 34-signer set signed and HFAD also has (a control across data sets where
the model does read new people): 34-set to 34-set, 34-set to dictionary, 34-set to HFAD, HFAD to dictionary, HFAD-HFAD.
For every question clip: the distance to the same word of the other side, and to K other words drawn at random.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import psl_same_sign_check as S  # noqa: E402

K = 8
HFAD = S.HFAD
NO = ("Person_014",)          # his clips are upside down (plan Addendum 50)
MAX_W34 = 6                   # 34-set people per word (the first six by name), one clip each


def arm_cost(q, g_arms):
    return np.sqrt(((q[0][None, :, None] - g_arms[:, None, :]) ** 2).sum(-1)).mean(-1)


def dists(q, feats):
    """-> (combined distance, arm-only distance in shoulder widths) of q to each clip of feats."""
    gal = S.stack(feats)
    qm = S.mirrored(q)
    comb = np.minimum(S.dtw(S.frame_cost(q, *gal)), S.dtw(S.frame_cost(qm, *gal)))
    arm = np.minimum(S.dtw(arm_cost(q, gal[0])), S.dtw(arm_cost(qm, gal[0]))) * 2      # dtw divides by 2F: back to a per-frame mean
    return comb, arm


def compare(name, questions, answers, rng):
    """questions: [(word, feat)]; answers: {word: [feat, ...]} (another person or source). Per question: the same
    word's distance (nearest of its clips) and K other words' distances."""
    words = sorted(answers)
    same_c, same_a, diff_c, diff_a, wins = [], [], [], [], []
    for w, q in questions:
        if w not in answers:
            continue
        others = [x for x in words if x != w]
        pick = [others[i] for i in rng.choice(len(others), size=min(K, len(others)), replace=False)]
        feats, owner = [], []
        for j, x in enumerate([w] + pick):
            for f in answers[x]:
                feats.append(f)
                owner.append(j)
        c, a = dists(q, feats)
        owner = np.array(owner)
        pc = np.array([c[owner == j].min() for j in range(len(pick) + 1)])
        pa = np.array([a[owner == j].min() for j in range(len(pick) + 1)])
        same_c.append(pc[0]); same_a.append(pa[0])
        diff_c.extend(pc[1:]); diff_a.extend(pa[1:])
        wins.append(float((pc[1:] > pc[0]).mean()))
    same_c, same_a, diff_c, diff_a = map(np.array, (same_c, same_a, diff_c, diff_a))
    r = {"questions": int(len(same_c)),
         "same_median": float(np.median(same_c)), "diff_median": float(np.median(diff_c)),
         "same_q25": float(np.percentile(same_c, 25)), "same_q75": float(np.percentile(same_c, 75)),
         "diff_q25": float(np.percentile(diff_c, 25)), "diff_q75": float(np.percentile(diff_c, 75)),
         "arm_same_median": float(np.median(same_a)), "arm_diff_median": float(np.median(diff_a)),
         "same_closer_than_a_different_word": float(np.mean(wins) * 100),
         "same_below_diff_p10": float((same_c < np.percentile(diff_c, 10)).mean() * 100)}
    print(f"{name:34s} n {r['questions']:5d} | same word {r['same_median']:.3f} ({r['same_q25']:.3f} to {r['same_q75']:.3f}) | "
          f"different word {r['diff_median']:.3f} ({r['diff_q25']:.3f} to {r['diff_q75']:.3f}) | arms only {r['arm_same_median']:.3f} "
          f"vs {r['arm_diff_median']:.3f} | same closer than a different word {r['same_closer_than_a_different_word']:.1f} % | "
          f"same word clearly close {r['same_below_diff_p10']:.1f} %")
    return r, same_c, diff_c


def main() -> int:
    import y2_pack as P
    from rumooz_ml.psl_sent.pack import PointsPack, prepare
    from rumooz_ml.psl_sent.y_data import sign_range
    plan, tests = P.y22_plan_from_columns()
    people = defaultdict(set)
    for r in plan["train"]:
        people[r["token"]].add(r["person"])
    held = tests["heldout"]
    one = sorted({it["ref"] for it in held if len(people.get(it["ref"], ())) == 1})
    many = sorted({it["ref"] for it in held if len(people.get(it["ref"], ())) >= 8})
    print(f"part 1 words (one training person): {len(one)}; part 2 words (8+ training people, HFAD has them): {len(many)}")
    packs = {"points": PointsPack(str(P.POINTS_PACK)), "extra": PointsPack(str(P.EXTRA_PACK))}

    def feat(pack, key):
        c = prepare(packs[pack].raw(key))
        lo, hi = sign_range(c)
        return S.cut(c.seq, lo, hi)

    want = set(one) | set(many)
    dict_f = defaultdict(list)
    w34_f = defaultdict(dict)                     # word -> person -> feat (first clip)
    for r in plan["train"]:
        if r["token"] not in want:
            continue
        if r["person"] == "psl_dict":
            dict_f[r["token"]].append(feat(r["pack"], r["key"]))
        elif r["token"] in many and r["person"] not in NO and r["person"] not in w34_f[r["token"]]:
            if len(w34_f[r["token"]]) < 40:
                w34_f[r["token"]][r["person"]] = (r["pack"], r["key"])
    for w in list(w34_f):
        keep = sorted(w34_f[w])[:MAX_W34]
        w34_f[w] = {p: feat(*w34_f[w][p]) for p in keep}
    hf = {sg: {} for sg in HFAD}
    for it in held:
        if it["ref"] in want:
            hf[it["signer"]][it["ref"]] = feat(it["pack"], it["id"])
    del packs
    rng = np.random.default_rng(20261206)
    res = {"K": K, "part1_words": len(one), "part2_words": len(many), "part1": {}, "part2": {}}

    def hq(words, sgs=HFAD):
        return [(w, hf[sg][w]) for sg in sgs for w in words if w in hf[sg]]

    print("\n== part 1: the", len(one), "words that only the dictionary signer signed in training")
    keep = {}
    for sg in HFAD:
        for sg2 in HFAD:
            if sg < sg2:
                a = {w: [hf[sg2][w]] for w in one if w in hf[sg2]}
                res["part1"][f"{sg} to {sg2}"], *_ = compare(f"{sg} to {sg2}", hq(one, (sg,)), a, rng)
    a = {w: [hf[sg][w]] for sg in HFAD[1:] for w in one}       # placeholder to keep names clear below
    allh_q, allh_same, allh_diff = [], [], []
    for sg in HFAD:
        for sg2 in HFAD:
            if sg != sg2:
                _, s_, d_ = compare(f"  ({sg} to {sg2})", hq(one, (sg,)), {w: [hf[sg2][w]] for w in one if w in hf[sg2]}, rng)
                allh_same.append(s_); allh_diff.append(d_)
    allh_same, allh_diff = np.concatenate(allh_same), np.concatenate(allh_diff)
    for sg in HFAD:
        res["part1"][f"{sg} to dictionary"], *_ = compare(f"{sg} to dictionary", hq(one, (sg,)), {w: dict_f[w] for w in one}, rng)
    r, d_same, d_diff = compare("ALL HFAD to dictionary", hq(one), {w: dict_f[w] for w in one}, rng)
    res["part1"]["ALL HFAD to dictionary"] = r
    # a line between "same sign" and "another word", set on HFAD-HFAD only: the value that best splits the two
    cand = np.quantile(np.concatenate([allh_same, allh_diff]), np.linspace(0.02, 0.98, 97))
    acc = [((allh_same < t).mean() + (allh_diff >= t).mean()) / 2 for t in cand]
    t = float(cand[int(np.argmax(acc))])
    res["part1"]["line"] = {
        "value": t, "set_on": "HFAD to HFAD, same word against different word",
        "hfad_hfad_same_below": float((allh_same < t).mean() * 100), "hfad_hfad_diff_below": float((allh_diff < t).mean() * 100),
        "hfad_dict_same_below": float((d_same < t).mean() * 100), "hfad_dict_diff_below": float((d_diff < t).mean() * 100),
        "hfad_hfad_same_median": float(np.median(allh_same)), "hfad_hfad_diff_median": float(np.median(allh_diff)),
        "hfad_dict_same_median": float(np.median(d_same)), "hfad_dict_diff_median": float(np.median(d_diff))}
    L = res["part1"]["line"]
    print(f"\nHFAD-HFAD (6 directions): same word {L['hfad_hfad_same_median']:.3f}, different word {L['hfad_hfad_diff_median']:.3f}")
    print(f"HFAD-dictionary:          same word {L['hfad_dict_same_median']:.3f}, different word {L['hfad_dict_diff_median']:.3f}")
    print(f"line at {t:.3f} (best split of HFAD-HFAD same against different): below the line = 'as close as the same sign'")
    print(f"   HFAD-HFAD same word {L['hfad_hfad_same_below']:.1f} % | HFAD-HFAD different word {L['hfad_hfad_diff_below']:.1f} %")
    print(f"   HFAD-dict same word {L['hfad_dict_same_below']:.1f} % | HFAD-dict different word {L['hfad_dict_diff_below']:.1f} %")

    print("\n== part 2: the", len(many), "words many people of the 34-signer set signed (control across data sets)")
    w34_people = sorted({p for w in many for p in w34_f[w]})
    print("34-set people used:", len(w34_people), "| per word:", sorted({len(w34_f[w]) for w in many}))
    q34 = [(w, f) for w in many for p, f in w34_f[w].items()]
    # 34-set to 34-set: each question against the OTHER people's clips of the words
    s_all, d_all, wins = [], [], []
    for w in many:
        for p, f in w34_f[w].items():
            ans = {x: [g for p2, g in w34_f[x].items() if p2 != p] for x in many}
            ans = {x: v for x, v in ans.items() if v}
            _r, s_, d_ = None, None, None
            words = sorted(ans)
            others = [x for x in words if x != w]
            pick = [others[i] for i in rng.choice(len(others), size=min(K, len(others)), replace=False)]
            feats, owner = [], []
            for j, x in enumerate([w] + pick):
                for g in ans[x]:
                    feats.append(g); owner.append(j)
            c, _a = dists(f, feats)
            owner = np.array(owner)
            # mean over the other people (not the nearest), so that many answer clips do not flatter this line
            pc = np.array([np.median(c[owner == j]) for j in range(len(pick) + 1)])
            s_all.append(pc[0]); d_all.extend(pc[1:]); wins.append(float((pc[1:] > pc[0]).mean()))
    s_all, d_all = np.array(s_all), np.array(d_all)
    res["part2"]["34-set to 34-set (median over the other people)"] = {
        "questions": int(len(s_all)), "same_median": float(np.median(s_all)), "diff_median": float(np.median(d_all)),
        "same_closer_than_a_different_word": float(np.mean(wins) * 100), "same_below_line": float((s_all < t).mean() * 100),
        "diff_below_line": float((d_all < t).mean() * 100)}
    print(f"{'34-set to 34-set (one other person)':34s} n {len(s_all):5d} | same word {np.median(s_all):.3f} | different word "
          f"{np.median(d_all):.3f} | same closer than a different word {np.mean(wins) * 100:.1f} % | below the line: same "
          f"{(s_all < t).mean() * 100:.1f} %, different {(d_all < t).mean() * 100:.1f} %")
    one34 = {w: [sorted(w34_f[w].items())[0][1]] for w in many}          # one 34-set person per word as the answer side
    for name, qs, ans in (
        ("34-set to dictionary", q34, {w: dict_f[w] for w in many}),
        ("34-set to HFAD (hfad_m1)", q34, {w: [hf["hfad_m1"][w]] for w in many if w in hf["hfad_m1"]}),
        ("34-set to HFAD (person205)", q34, {w: [hf["person205"][w]] for w in many if w in hf["person205"]}),
        ("34-set to HFAD (person255)", q34, {w: [hf["person255"][w]] for w in many if w in hf["person255"]}),
        ("HFAD to dictionary", hq(many), {w: dict_f[w] for w in many}),
        ("HFAD to one 34-set person", hq(many), one34),
        ("hfad_m1 to person205", hq(many, ("hfad_m1",)), {w: [hf["person205"][w]] for w in many if w in hf["person205"]}),
        ("person205 to person255", hq(many, ("person205",)), {w: [hf["person255"][w]] for w in many if w in hf["person255"]}),
        ("hfad_m1 to person255", hq(many, ("hfad_m1",)), {w: [hf["person255"][w]] for w in many if w in hf["person255"]}),
    ):
        ans = {w: v for w, v in ans.items() if v}                 # a word without a clip on the answer side is left out
        print(f"   ({name}: {len(ans)} words on the answer side)")
        r, s_, d_ = compare(name, qs, ans, rng)
        r["same_below_line"] = float((s_ < t).mean() * 100)
        r["diff_below_line"] = float((d_ < t).mean() * 100)
        print(f"      below the line: same word {r['same_below_line']:.1f} %, different word {r['diff_below_line']:.1f} %")
        res["part2"][name] = r
    out = ROOT / "results/analysis_same_sign/distances.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
