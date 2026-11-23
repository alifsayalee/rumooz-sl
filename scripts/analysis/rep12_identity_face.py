r"""Runbook step 7 (plan docs/ml/HFAD_REP12_PLAN.md §9 item 6): is a new HFAD replication signer the same person as
HFAD-old's signer, Hassan, one of the 16 dictionary signer groups, or another replication signer already converted?
Face shape from the points only (no model, no recognition), both sides on the MediaPipe Tasks extractor.

    .venv\Scripts\python -I scripts\analysis\rep12_identity_face.py --signer person255 --angle front
    .venv\Scripts\python -I scripts\analysis\rep12_identity_face.py --signer person205 --angle front --selftest

Method = scripts/analysis/hfad_rep_identity_tasks_face.py part 1b, with the target and the candidates as arguments:
  face geometry, frame selection, the 6 variants and generalised Procrustes are IMPORTED from
  hfad_rep_identity_face_body.py (not copied). Clip order is the same: target first, then the other replication
  signers, then HFAD / Hassan / dictionary (legacy and Tasks twin of each clip, as there). Legacy clips only enter
  the common Procrustes frame; every distance and threshold below uses Tasks clips only.
Criterion, word for word as hfad_rep_identity_tasks_face.py (fixed 23 Nov 2026 before person205's numbers):
  statistic  = median clip-pair face-shape distance target-to-X, in each of the 6 variants;
  S          = max( largest within-person median among Tasks persons with >= 5 clips after dropping persons whose
               within-person median is > 2x the median of all within-person medians ; Hassan's across-video median );
  "different person (strong evidence)": target-to-X median > S in all 6 variants;
  "same person (strong evidence)": median <= S in all 6 variants AND X ranked 1st in all 6 with a gap to the 2nd
               larger than the median within-person spread;
  otherwise "cannot tell".
New here: the other replication signers already converted (data/landmarks/hfad_rep/<person>_<angle>/ with a
788-row manifest) are candidates too, and also count as known persons for S (as the target itself does).
--selftest (person205 only): no other replication signer is added, so the population is exactly the published one;
the verdicts and medians are compared with results/analysis_hfad_rep/identity/tasks_identity_verdicts.csv.

Writes to results/analysis_hfad_rep12/<person>_<angle>/ (prefix "selftest_" with --selftest):
  identity_verdicts.csv, identity_thresholds.json, identity_summary.md (+ selftest_identity_vs_published.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import hfad_rep_identity_face_body as fb  # noqa: E402  (definitions only; its main() is never called)
import rep12_common as rc  # noqa: E402

LM = rc.LANDMARKS
TK = rc.TASKS
DIFF = "different person (strong evidence)"
SAME = "same person (strong evidence)"
CANT = "cannot tell"

# plan §3 consequences (text of the plan, shortened), printed next to a verdict that is not "different"
CONSEQUENCE = {
    "hfad": "same as HFAD-old's signer: allowed in either role; as TEST, HFAD-old and this signer are reported as one person",
    "hassan": "same as Hassan: never in training; as TEST, not counted (a second recording of Hassan)",
    "dictionary": "same as a dictionary signer: as TEST, descriptive only (not unseen); as TRAIN, allowed",
    "replication": "same / cannot tell vs another replication signer: both take the role of the code with the smaller u; "
                   "as TEST they count as one person",
}


def complete_set():
    """Tasks files listed ok + validated in the extractor's report (as hfad_rep_identity_tasks_face.complete_set)."""
    ok = set()
    with open(TK / "_tasks_reextract_report.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["status"] == "ok" and r["validate"] == "ok":
                ok.add(Path(r["out"]).as_posix().split("data/landmarks/tasks/")[-1])
    return ok


def kind_of(person: str) -> str:
    if person == "hfad":
        return "hfad"
    if person == "hassan":
        return "hassan"
    if person.startswith("dict:"):
        return "dictionary"
    return "replication"


def sources(target: tuple[str, str], others: list[tuple[str, str]]):
    """(meta, path) in the order of hfad_rep_identity_tasks_face.sources, with the target first and the other
    replication signers (Tasks only, no legacy twin) right after it."""
    sig = {r["word_id"]: r for r in rc.read_rows(ROOT / "results/analysis_m3/psl_signer_visual.csv")}
    for code, ang in [target] + list(others):
        lab = f"{code}_{ang}"
        for p in sorted(rc.signer_dir(code, ang).glob("*.npz")):
            yield {"ext": "tasks", "dataset": lab, "person": lab, "session": "", "clip": p.stem}, p
    items = [("hfad", p, "hfad", "") for p in sorted((LM / "hfad").glob("*.npz"))]
    items += [("hassan", p, "hassan", p.stem.rsplit("_", 1)[0]) for p in sorted((LM / "hassan").glob("*.npz"))]
    for p in sorted((LM / "psl_dictionary").glob("*/*.npz")):
        s = sig.get(p.stem.split("-", 1)[0])
        if s:
            items.append(("dictionary", p, "dict:" + s["signer_cluster"], ""))
    for ds_, p, person, sess in items:
        rel = p.relative_to(LM).as_posix()
        base = {"dataset": ds_, "person": person, "session": sess, "clip": rel}
        yield {**base, "ext": "legacy"}, p
        yield {**base, "ext": "tasks"}, TK / rel


def collect(target, others, log_every=200) -> list[dict]:
    """Load the clips ONE BY ONE and keep only their clip-mean face shapes (fb.FaceAcc)."""
    acc = fb.FaceAcc()
    for k, (meta, path) in enumerate(sources(target, others)):
        lm, m = fb.load(path)
        w, h = int(m.get("width") or 640), int(m.get("height") or 480)
        acc.add({**meta, "w": w, "h": h}, lm, w, h)
        del lm
        if k % log_every == 0:
            print(k, meta["ext"], meta["dataset"], flush=True)
    return acc.rows


def verdicts(rows: list[dict], target_label: str) -> tuple[list[dict], dict]:
    """The criterion of hfad_rep_identity_tasks_face.py part 1b, with `target_label` in place of person205."""
    verdict_rows, thr_all = {}, {}
    for s, d in fb.VARIANTS:
        key = f"{s}{d}d"
        idx = [i for i, r in enumerate(rows) if key in r["means"]]
        M, _ = fb.gpa(np.stack([rows[i]["means"][key] for i in idx]))
        V = M.reshape(len(idx), -1)
        del M
        sq = (V ** 2).sum(1)
        Dm = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * V @ V.T, 0)) * 100
        del V
        meta = [rows[i] for i in idx]
        ext = np.array([r["ext"] for r in meta])
        per = np.array([r["person"] for r in meta])
        T = ext == "tasks"
        persons = sorted(set(per[T]))
        ix = {p: np.where(T & (per == p))[0] for p in persons}
        it = ix[target_label]
        med = {p: float(np.median(Dm[np.ix_(it, ix[p])])) for p in persons if p != target_label}
        same_known = {}
        for p in persons:
            if len(ix[p]) >= 5:
                same_known[p] = float(np.median(Dm[np.ix_(ix[p], ix[p])][np.triu_indices(len(ix[p]), 1)]))
        hz = ix["hassan"]
        sess = np.array([meta[i]["session"] for i in hz])
        hass_cross = float(np.median(Dm[np.ix_(hz, hz)][sess[:, None] != sess[None]]))
        wm = float(np.median(list(same_known.values())))
        rob = {p: v for p, v in same_known.items() if v <= 2 * wm}
        S = max(max(rob.values()), hass_cross)
        order = sorted(med, key=med.get)
        gap = med[order[1]] - med[order[0]]
        thr_all[key] = {"S": round(S, 3), "within_known": {p: round(v, 3) for p, v in same_known.items()},
                        "dropped": sorted(set(same_known) - set(rob)), "hassan_across_videos": round(hass_cross, 3),
                        "within_median": round(wm, 3), "gap_1st_2nd": round(gap, 3), "nearest": order[0]}
        for p in order:
            vr = verdict_rows.setdefault(p, {"candidate": p, "kind": kind_of(p), "clips": int(len(ix[p])),
                                             "diff_ok": True, "same_ok": True})
            vr[f"{key}_median"], vr[f"{key}_rank"] = round(med[p], 3), 1 + order.index(p)
            vr["diff_ok"] &= med[p] > S
            vr["same_ok"] &= med[p] <= S and order[0] == p and gap > wm
        del Dm
        print(key, "S", round(S, 3), "nearest", order[0], round(med[order[0]], 3), flush=True)
    out = []
    for p, vr in verdict_rows.items():
        diff_ok, same_ok = vr.pop("diff_ok"), vr.pop("same_ok")
        out.append({**vr, "verdict_same_extractor": DIFF if diff_ok else SAME if same_ok else CANT})
    out.sort(key=lambda r: r.get("full3d_rank", 999))
    return out, thr_all


def compare_published(out_rows: list[dict], published: Path = rc.P205_TASKS_VERDICTS) -> tuple[list[dict], dict]:
    """Self-test: our person205 rows against the published CSV (verdict, every median and rank)."""
    pub = {r["candidate"]: r for r in rc.read_rows(published)}
    mine = {r["candidate"]: r for r in out_rows}
    keys = [f"{s}{d}d" for s, d in fb.VARIANTS]
    rows, n_verdict_diff, max_med = [], 0, 0.0
    n_rank_diff = 0
    for c in sorted(set(pub) | set(mine)):
        a, b = pub.get(c), mine.get(c)
        row = {"candidate": c, "published_verdict": a["verdict_same_extractor"] if a else "(absent)",
               "new_verdict": b["verdict_same_extractor"] if b else "(absent)"}
        row["verdict_equal"] = int(bool(a and b and a["verdict_same_extractor"] == b["verdict_same_extractor"]))
        n_verdict_diff += 1 - row["verdict_equal"]
        for k in keys:
            pm = float(a[f"{k}_median"]) if a and a.get(f"{k}_median") not in (None, "") else None
            nm = b.get(f"{k}_median") if b else None
            row[f"{k}_median_abs_diff"] = round(abs(pm - nm), 4) if pm is not None and nm is not None else ""
            if row[f"{k}_median_abs_diff"] != "":
                max_med = max(max_med, row[f"{k}_median_abs_diff"])
            pr = int(a[f"{k}_rank"]) if a and a.get(f"{k}_rank") not in (None, "") else None
            nr = b.get(f"{k}_rank") if b else None
            row[f"{k}_rank_equal"] = int(pr == nr)
            n_rank_diff += 1 - row[f"{k}_rank_equal"]
        rows.append(row)
    summ = {"candidates_published": len(pub), "candidates_new": len(mine), "verdicts_different": n_verdict_diff,
            "ranks_different": n_rank_diff, "largest_median_abs_diff": round(max_med, 4),
            "note": "published medians are rounded to 3 decimals, so differences up to 0.0005 are rounding"}
    return rows, summ


def summary_md(target_label, role, out_rows, thr, others, selftest_summ=None) -> str:
    n = {v: sum(r["verdict_same_extractor"] == v for r in out_rows) for v in (DIFF, CANT, SAME)}
    L = [f"# Identity check of {target_label} (runbook step 7)", "",
         "Points only, no model. Both sides on the MediaPipe Tasks extractor. Method and criterion: "
         "`scripts/analysis/rep12_identity_face.py` (= `hfad_rep_identity_tasks_face.py` part 1b, word for word).", "",
         f"- Role written in `configs/rep12_roles.csv`: **{role}**.",
         f"- Other replication signers used as candidates: {', '.join(f'{a}_{b}' for a, b in others) or 'none'}.",
         f"- Verdicts: {n[DIFF]} different, {n[CANT]} cannot tell, {n[SAME]} same (of {len(out_rows)} candidates).", "",
         "| Candidate | Kind | Clips | Verdict | full3d median / rank | S (full3d) |", "|---|---|---|---|---|---|"]
    for r in out_rows:
        L.append(f"| {r['candidate']} | {r['kind']} | {r['clips']} | {r['verdict_same_extractor']} | "
                 f"{r.get('full3d_median', '')} / {r.get('full3d_rank', '')} | {thr['full3d']['S']} |")
    flagged = [r for r in out_rows if r["verdict_same_extractor"] != DIFF]
    L += ["", "## What plan §3 says for the verdicts that are not \"different\"", ""]
    if not flagged:
        L.append("None: every candidate is \"different person (strong evidence)\".")
    for r in flagged:
        L.append(f"- {r['candidate']} ({r['verdict_same_extractor']}): {CONSEQUENCE[r['kind']]}.")
    hard = [r["candidate"] for r in flagged if r["kind"] in ("hfad", "hassan", "replication")]
    if hard:
        L += ["", f"**FLAG for the architect:** not \"different\" against {', '.join(hard)}."]
    L += ["", "## Thresholds S per variant", "", "| Variant | S | within-person median | dropped | nearest | gap 1st-2nd |",
          "|---|---|---|---|---|---|"]
    for k, t in thr.items():
        L.append(f"| {k} | {t['S']} | {t['within_median']} | {', '.join(t['dropped']) or '-'} | {t['nearest']} | "
                 f"{t['gap_1st_2nd']} |")
    if selftest_summ:
        L += ["", "## Self-test against person205's published verdicts", "", "```", json.dumps(selftest_summ, indent=1),
              "```"]
    L += ["", "Reading: \"different\" needs the median face distance above the same-person level S in all six "
          "variants; \"cannot tell\" means at least one variant did not separate them. Few clips (1-3) for a "
          "dictionary group make its median noisy."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", required=True, help="person code, for example person255")
    ap.add_argument("--angle", default="front")
    ap.add_argument("--selftest", action="store_true",
                    help="person205 only: no other replication signer; compare with the published verdicts")
    a = ap.parse_args(argv)
    target = (a.signer, a.angle)
    label = rc.tag(*target)
    if not rc.is_converted(*target):
        raise SystemExit(f"{label}: not converted yet (no manifest.csv with {rc.EXPECTED_CLIPS} rows)")
    if a.selftest and label != "person205_front":
        raise SystemExit("--selftest is for person205_front only")
    others = [] if a.selftest else [s for s in rc.converted_signers() if s != target]
    need = complete_set()
    missing = [m["clip"] for m, _ in sources(target, []) if m["ext"] == "tasks" and m["dataset"] != label
               and m["clip"] not in need]
    if missing:
        raise SystemExit(f"NOT READY: {len(missing)} Tasks files not complete, e.g. {missing[:5]}")
    role = rc.role_of(a.signer)
    rows = collect(target, others)
    out_rows, thr = verdicts(rows, label)
    del rows
    out = rc.out_dir(*target)
    pre = "selftest_" if a.selftest else ""
    fields = list(dict.fromkeys(k for r in out_rows for k in r))
    rc.write_csv(out / f"{pre}identity_verdicts.csv", out_rows, fields)
    st_summ = None
    if a.selftest:
        cmp_rows, st_summ = compare_published(out_rows)
        rc.write_csv(out / "selftest_identity_vs_published.csv", cmp_rows)
        print("SELFTEST", json.dumps(st_summ), flush=True)
    (out / f"{pre}identity_thresholds.json").write_text(json.dumps(
        {"target": label, "others": [f"{x}_{y}" for x, y in others], "thresholds": thr,
         "verdicts": {r["candidate"]: r["verdict_same_extractor"] for r in out_rows}}, indent=1), encoding="utf-8")
    (out / f"{pre}identity_summary.md").write_text(summary_md(label, role, out_rows, thr, others, st_summ),
                                                   encoding="utf-8")
    for r in out_rows:
        print(f"{r['candidate']:26s} clips={r['clips']:3d} {r['verdict_same_extractor']}  "
              + " ".join(f"{k.split('_')[0]}={r[k]}/{r[k.replace('median', 'rank')]}" for k in r if k.endswith("_median")))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
