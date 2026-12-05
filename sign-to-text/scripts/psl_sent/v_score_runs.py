r"""Stage V scores (PSL_SENTENCE_PLAN.md, Addendum 35, V.3), from the stage-V run folders (settings.json, done.json,
decoded.jsonl) and the base lines. No torch.

    python -I scripts/psl_sent/v_score_runs.py [--runs <psl_sent_v_runs>] [--out results/psl_sent/stage_v] [--steps 3000]
        [--w-runs <psl_sent_w_runs>] [--k1-base <dir of P1..P5.jsonl>] [--l-runs <psl_sent_l_runs>]

Base lines (always the 3,000-step runs of their stage):
  w34 n = 26   stage W's W1_c1_n26_o0_3000 (93.08 %, 794 of 853)
  w34 n = 8    stage W's W1_c1_n08_o{0,1,2}_3000
  paksign      the five K1 models of stage K, their 52 scores per test clip written by l_train_run.py --decode-k-model
               (<k1-base>/P1..P5.jsonl, tokens in P*.meta.json); filling: stage L's L3_K1_S_P*_3000 runs
Writes <out>/RESULTS.md and <out>/results.json. Numbers only:
  - every single model's top-1 (correct / n) per run, and the mean over the orders / signers (plain mean of the
    percentages, as stages K and L);
  - the votes (l_data.vote: the one-sign log-scores of the four members added per test clip, the highest sum is the
    answer; a tie goes to the first sign): seeds = base + S100 + S200 + S300, groups = base + G1 + G2 + G3, filled groups
    = F + FG1 + FG2 + FG3 (w34 n = 26 and paksign); for w34 n = 26 also the seeds and groups votes with B in place of
    the stage-W run;
  - for every vote the clips it turned right (base line wrong, vote right) and wrong (base line right, vote wrong),
    against the setting's base line (the votes with B: against B);
  - the readings of V.3 applied mechanically: F - base, each vote - base, filled groups - groups vote, filled groups - F:
    >= +3 points "helps", <= -3 "hurts", between "no difference"; groups vote - seeds vote: >= +2 "the groups add
    something beyond voting", <= -2 "groups below seeds", between "no difference";
  - B's top-1 next to 93.08 %.
Before scores are added, all members of a vote must have the same sign list (same order), the same test clip ids and
the same reference per clip; otherwise the vote is refused (listed under problems). A missing run is named and every
reading that needs it is withheld.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml.psl_sent.l_data import vote  # noqa: E402
from rumooz_ml.psl_sent.v_data import (FILLED_GROUP_VARIANTS, GROUP_VARIANTS, N_RUNS, S_FOLDS,  # noqa: E402
                                       SEED_VARIANTS, run_name, turned)

V_RUNS = "results/kaggle_alifsayali_rumooz-psl-sent-v/psl_sent_v_runs"
W_RUNS = "results/kaggle_alifsayali_rumooz-psl-sent-w/psl_sent_w_runs"
K1_BASE = "results/psl_sent/stage_v/k1_base_scores"
L_RUNS = "results/kaggle_alifsayali_rumooz-psl-sent-l/psl_sent_l_runs"
OUT = "results/psl_sent/stage_v"
BASE_STEPS = 3000
HELP_POINTS = 3.0
GROUPS_POINTS = 2.0
W26_BASE = {"top1": 93.08, "correct": 794, "n": 853}          # Addendum 33
SETTINGS = (
    # key, label, units (unit key, kind, a, b), the members besides 'base', the votes
    ("w34_n26", "W34, 26 training signers (order 0)", [("o0", "w34", 26, 0)],
     ("B", "F") + GROUP_VARIANTS + SEED_VARIANTS + FILLED_GROUP_VARIANTS,
     ("seeds", "groups", "filled_groups", "seeds_B", "groups_B")),
    ("w34_n8", "W34, 8 training signers (orders 0, 1, 2)", [(f"o{o}", "w34", 8, o) for o in (0, 1, 2)],
     ("F",) + GROUP_VARIANTS + SEED_VARIANTS, ("seeds", "groups")),
    ("paksign", "PakSign from the PSL model (K1, protocol S)", [(p, "paksign", "S", p) for p in S_FOLDS],
     ("F",) + GROUP_VARIANTS + SEED_VARIANTS + FILLED_GROUP_VARIANTS, ("seeds", "groups", "filled_groups")),
)
VOTES = {"seeds": ("base",) + SEED_VARIANTS, "groups": ("base",) + GROUP_VARIANTS,
         "filled_groups": ("F",) + FILLED_GROUP_VARIANTS,
         "seeds_B": ("B",) + SEED_VARIANTS, "groups_B": ("B",) + GROUP_VARIANTS}
VOTE_REF = {"seeds": "base", "groups": "base", "filled_groups": "base", "seeds_B": "B", "groups_B": "B"}
VOTE_LABEL = {"seeds": "seeds vote (base + S100 + S200 + S300)", "groups": "groups vote (base + G1 + G2 + G3)",
              "filled_groups": "filled groups vote (F + FG1 + FG2 + FG3)",
              "seeds_B": "seeds vote with B (B + S100 + S200 + S300)",
              "groups_B": "groups vote with B (B + G1 + G2 + G3)"}


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(k: int, n: int):
    return None if not n else 100.0 * k / n


def mean_or_none(xs: list, n: int):
    return statistics.mean(xs) if len(xs) == n and n else None


def reading(diff, points: float, up: str, down: str):
    if diff is None:
        return None
    return up if diff >= points else (down if diff <= -points else "no difference")


def sub(x, y):
    return None if x is None or y is None else x - y


def member_from_dir(d: Path, stage: str, **want) -> dict | None:
    """A finished run folder of `stage` (settings.json with that stage and the wanted values, done.json,
    decoded.jsonl) -> member; None when it is missing or not finished."""
    sp = d / "settings.json"
    if not (sp.exists() and (d / "done.json").exists() and (d / "decoded.jsonl").exists()):
        return None
    s = json.loads(sp.read_text(encoding="utf-8"))
    if s.get("stage") != stage or any(str(s.get(k)) != str(v) for k, v in want.items()):
        return None
    return {"name": d.name, "tokens": list(s["tokens"]), "rows": read_rows(d / "decoded.jsonl")}


class Sources:
    def __init__(self, runs: Path, w_runs: Path, k1_base: Path, l_runs: Path, steps: int):
        self.runs, self.w_runs, self.k1_base, self.l_runs, self.steps = runs, w_runs, k1_base, l_runs, steps

    def get(self, key: str, kind: str, a, b) -> tuple[str, dict | None]:
        """-> (name or path of the member, member or None)."""
        if key == "base" and kind == "w34":
            name = f"W1_c1_n{int(a):02d}_o{int(b)}_{BASE_STEPS}"
            return name, member_from_dir(self.w_runs / name, "W", exp="curve", arm="c1", n=a, order_seed=b)
        if key == "base":
            p = self.k1_base / f"{b}.jsonl"
            mp = p.with_suffix(".meta.json")
            if not (p.exists() and mp.exists()):
                return str(p), None
            meta = json.loads(mp.read_text(encoding="utf-8"))
            if meta.get("arm") != "K1" or str(meta.get("fold")) != str(b) or meta.get("protocol") != "S":
                return str(p), None
            return str(p), {"name": str(p), "tokens": list(meta["tokens"]), "rows": read_rows(p)}
        if key == "F" and kind == "paksign":
            name = f"L3_K1_S_{b}_{BASE_STEPS}"
            return name, member_from_dir(self.l_runs / name, "L", variant="L3", arm="K1", protocol="S", fold=b)
        name = run_name(kind, key, a, b, self.steps)
        return name, member_from_dir(self.runs / name, "V", variant=key)


def consistent(members: list[dict]) -> str | None:
    """None when every member has the same sign list, the same test clip ids (no id twice) and the same reference per
    clip; else what differs."""
    toks = members[0]["tokens"]
    for m in members[1:]:
        if m["tokens"] != toks:
            return f"the sign lists of {members[0]['name']} and {m['name']} differ"
    ids0 = [r["id"] for r in members[0]["rows"]]
    if len(set(ids0)) != len(ids0):
        return f"{members[0]['name']} has a test clip twice"
    ref0 = {r["id"]: r["ref"] for r in members[0]["rows"]}
    for m in members[1:]:
        ids = [r["id"] for r in m["rows"]]
        if len(set(ids)) != len(ids) or set(ids) != set(ids0):
            return f"the test clips of {members[0]['name']} and {m['name']} differ"
        if any(ref0[r["id"]] != r["ref"] for r in m["rows"]):
            return f"the references of {members[0]['name']} and {m['name']} differ"
    return None


def ok_by_id(m: dict) -> dict:
    return {r["id"]: r["top1"] == r["ref"] for r in m["rows"]}


def do_vote(members: list[dict], ref: dict) -> dict:
    """members already checked by consistent(); ref = the single model the turned counts are taken against (a member
    with the same clips)."""
    tokens = members[0]["tokens"]
    by_id = [{r["id"]: r for r in m["rows"]} for m in members]
    ids = [r["id"] for r in members[0]["rows"]]
    ok = {}
    for i in ids:
        _, j = vote([b[i]["scores"] for b in by_id])
        ok[i] = tokens[j] == by_id[0][i]["ref"]
    base_ok = ok_by_id(ref)
    t = turned([base_ok[i] for i in ids], [ok[i] for i in ids])
    k = sum(ok.values())
    return {"members": [m["name"] for m in members], "against": ref["name"], "n": len(ids), "correct": k,
            "top1": pct(k, len(ids)), **t}


def score(src: Sources) -> dict:
    problems: list[str] = []
    missing: set[str] = set()
    res = {"runs_dir": str(src.runs), "w_runs": str(src.w_runs), "k1_base": str(src.k1_base),
           "l_runs": str(src.l_runs), "steps": src.steps, "base_steps": BASE_STEPS,
           "constants": {"help_points": HELP_POINTS, "groups_points": GROUPS_POINTS, "w26_base": W26_BASE},
           "settings": {}, "problems": problems}
    n_v_done = 0
    for skey, label, units, keys, votes in SETTINGS:
        per_unit = {}
        for ukey, kind, a, b in units:
            mem, names = {}, {}
            for key in ("base",) + keys:
                name, m = src.get(key, kind, a, b)
                names[key] = name
                if m is None:
                    missing.add(name)
                else:
                    mem[key] = m
                    if not (key == "base" or (key == "F" and kind == "paksign")):
                        n_v_done += 1
            singles = {}
            for key in ("base",) + keys:
                m = mem.get(key)
                if m is None:
                    singles[key] = None
                    continue
                k = sum(1 for r in m["rows"] if r["top1"] == r["ref"])
                singles[key] = {"name": m["name"], "correct": k, "n": len(m["rows"]), "top1": pct(k, len(m["rows"]))}
            # the filling comparison needs the same clips in F and the base line
            if "F" in mem and "base" in mem:
                why = consistent([mem["base"], mem["F"]])
                if why:
                    problems.append(f"{skey} {ukey} filling: {why}; F withheld")
                    singles["F"] = None
            vres = {}
            for vk in votes:
                need = VOTES[vk]
                if any(x not in mem for x in need) or VOTE_REF[vk] not in mem:
                    vres[vk] = None
                    continue
                ms = [mem[x] for x in need]
                why = consistent(ms + [mem[VOTE_REF[vk]]])
                if why:
                    problems.append(f"{skey} {ukey} {vk}: {why}; vote refused")
                    vres[vk] = None
                    continue
                vres[vk] = do_vote(ms, mem[VOTE_REF[vk]])
            per_unit[ukey] = {"names": names, "singles": singles, "votes": vres}
        nu = len(units)
        ukeys = [u[0] for u in units]
        single_mean = {key: mean_or_none([per_unit[u]["singles"][key]["top1"] for u in ukeys
                                          if per_unit[u]["singles"][key]], nu) for key in ("base",) + keys}
        vote_sum = {}
        for vk in votes:
            xs = [per_unit[u]["votes"][vk] for u in ukeys]
            if all(xs):
                vote_sum[vk] = {"mean": statistics.mean(x["top1"] for x in xs),
                                "correct": sum(x["correct"] for x in xs), "n": sum(x["n"] for x in xs),
                                "turned_right": sum(x["turned_right"] for x in xs),
                                "turned_wrong": sum(x["turned_wrong"] for x in xs)}
            else:
                vote_sum[vk] = None
        vm = {vk: (vote_sum[vk] or {}).get("mean") for vk in votes}
        base = single_mean["base"]
        rd = {}
        if "F" in keys:
            d = sub(single_mean["F"], base)
            rd["filling_F_minus_base"] = {"diff": d, "reading": reading(d, HELP_POINTS, "helps", "hurts")}
        for vk in ("seeds", "groups", "filled_groups"):
            if vk in votes:
                d = sub(vm[vk], base)
                rd[f"{vk}_vote_minus_base"] = {"diff": d, "reading": reading(d, HELP_POINTS, "helps", "hurts")}
        d = sub(vm.get("groups"), vm.get("seeds"))
        rd["groups_vote_minus_seeds_vote"] = {"diff": d, "reading": reading(
            d, GROUPS_POINTS, "the groups add something beyond voting", "groups below seeds")}
        if "filled_groups" in votes:
            d = sub(vm["filled_groups"], vm.get("groups"))
            rd["filled_groups_minus_groups_vote"] = {"diff": d, "reading": reading(d, HELP_POINTS, "helps", "hurts")}
            d = sub(vm["filled_groups"], single_mean.get("F"))
            rd["filled_groups_minus_F"] = {"diff": d, "reading": reading(d, HELP_POINTS, "helps", "hurts")}
        out = {"label": label, "units": ukeys, "per_unit": per_unit, "single_means": single_mean,
               "votes": vote_sum, "readings": rd}
        if skey == "w34_n26":
            b = per_unit["o0"]["singles"].get("B")
            bl = per_unit["o0"]["singles"].get("base")
            out["B_next_to_stage_w"] = {"stage_w_reported": W26_BASE, "stage_w_run_here": bl, "B": b,
                                        "B_minus_stage_w": sub(b and b["top1"], bl and bl["top1"])}
            if bl and (bl["correct"], bl["n"]) != (W26_BASE["correct"], W26_BASE["n"]):
                problems.append(f"the stage-W base run gives {bl['correct']} of {bl['n']}, not 794 of 853")
        res["settings"][skey] = out
    res["missing_runs"] = sorted(missing)
    res["n_runs_found_done"] = n_v_done
    res["n_runs_expected"] = N_RUNS
    return res


# ------------------------------------------------------------------ markdown
def f(x, nd=2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def cell(s) -> str:
    return "-" if not s else f"{s['top1']:.2f} ({s['correct']}/{s['n']})"


def markdown(res: dict) -> str:
    L = ["# Stage V: gap filling and voting on the word models (PSL_SENTENCE_PLAN.md, Addendum 35): results", "",
         f"Made by scripts/psl_sent/v_score_runs.py from `{res['runs_dir']}` ({res['n_runs_found_done']} of "
         f"{res['n_runs_expected']} stage-V runs done, {res['steps']} steps) and the base lines: stage W "
         f"`{res['w_runs']}`, the K1 scores `{res['k1_base']}`, stage L `{res['l_runs']}` ({res['base_steps']} steps). "
         "Top-1 in percent of the test clips (correct / clips).", ""]
    if res["missing_runs"]:
        L += [f"**Missing runs ({len(res['missing_runs'])}); the readings that need them are withheld:** " +
              ", ".join(res["missing_runs"]), ""]
    if res["problems"]:
        L += ["**Problems:**", ""] + [f"- {p}" for p in res["problems"]] + [""]
    L += [f"Readings (V.3, fixed before the runs): F - base, each vote - base, filled groups - groups vote, filled "
          f"groups - F: >= +{HELP_POINTS:g} points helps, <= -{HELP_POINTS:g} hurts, between no difference; groups vote "
          f"- seeds vote: >= +{GROUPS_POINTS:g} the groups add something beyond voting, <= -{GROUPS_POINTS:g} groups "
          "below seeds, between no difference. Means are plain means of the per-run percentages. Turned right = base "
          "line wrong and vote right; turned wrong = base line right and vote wrong (summed over the runs).", ""]
    for skey, s in res["settings"].items():
        units = s["units"]
        L += [f"## {s['label']}", "", "### Single models", "",
              "| model | " + " | ".join(units) + " | mean |", "|---|" + "---|" * (len(units) + 1)]
        for key in s["single_means"]:
            lab = {"base": "base line", "F": "F" + (" (stage L, L3_K1)" if skey == "paksign" else "")}.get(key, key)
            L.append(f"| {lab} | " + " | ".join(cell(s["per_unit"][u]["singles"][key]) for u in units) +
                     f" | {f(s['single_means'][key])} |")
        L += ["", "### Votes", "", "| vote | " + " | ".join(units) + " | mean | turned right | turned wrong |",
              "|---|" + "---|" * (len(units) + 3)]
        for vk, v in s["votes"].items():
            L.append(f"| {VOTE_LABEL[vk]} | " + " | ".join(cell(s["per_unit"][u]["votes"][vk]) for u in units) +
                     f" | {f(v and v['mean'])} | {v['turned_right'] if v else '-'} | {v['turned_wrong'] if v else '-'} |")
        L += ["", "### Readings", "", "| comparison | difference (points) | reading |", "|---|---|---|"]
        for rk, r in s["readings"].items():
            L.append(f"| {rk.replace('_', ' ')} | {f(r['diff'])} | {r['reading'] or 'withheld'} |")
        if "B_next_to_stage_w" in s:
            b = s["B_next_to_stage_w"]
            L += ["", f"**B (the repeat of the stage-W run, with a model file):** {cell(b['B'])}; stage W reported "
                  f"{W26_BASE['top1']:.2f} % ({W26_BASE['correct']}/{W26_BASE['n']}); the stage-W run read here "
                  f"{cell(b['stage_w_run_here'])}; B - stage W: {f(b['B_minus_stage_w'])} points (no mark). The votes "
                  "with B in place of the stage-W run are in the votes table (their turned counts are against B)."]
        L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / V_RUNS))
    ap.add_argument("--out", default=str(ROOT / OUT))
    ap.add_argument("--steps", type=int, default=3000, help="the stage-V runs' steps (the base lines are 3,000)")
    ap.add_argument("--w-runs", default=str(ROOT / W_RUNS))
    ap.add_argument("--k1-base", default=str(ROOT / K1_BASE))
    ap.add_argument("--l-runs", default=str(ROOT / L_RUNS))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = score(Sources(Path(a.runs), Path(a.w_runs), Path(a.k1_base), Path(a.l_runs), a.steps))
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "RESULTS.md").write_text(markdown(res), encoding="utf-8")
    print(f"wrote {out / 'RESULTS.md'} and results.json; {res['n_runs_found_done']} of {res['n_runs_expected']} "
          f"stage-V runs done; missing {len(res['missing_runs'])}; problems {len(res['problems'])}", flush=True)
    for m in res["missing_runs"]:
        print("  missing: " + m, flush=True)
    for p in res["problems"]:
        print("  " + p, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
