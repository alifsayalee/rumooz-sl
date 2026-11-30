r"""Close the extractor gap of the person205 identity question (descriptive, numpy only, no model).
Uses our own videos re-extracted with the same MediaPipe Tasks HolisticLandmarker as person205
(data/landmarks/tasks/{hfad,hassan,psl_dictionary}), next to the legacy-Holistic versions of the same videos.

    .venv\Scripts\python -I scripts\analysis\hfad_rep_identity_tasks_face.py

1a  legacy vs Tasks on the SAME video (same person, same frames): clip-mean face-shape distance between the two
    extractions, against same-person / different-clip and different-person distances; and the person-level offset
    (mean legacy face vs mean Tasks face of one person).
1b  person205 against the Tasks versions of HFAD, Hassan and the 16 dictionary signers (both sides Tasks).
    Same-extractor criterion, fixed BEFORE these numbers were computed (see the report of 23 Nov 2026):
      population  = Tasks-extracted clips only (person205, HFAD, Hassan, dictionary); no legacy decoys;
      S           = max( largest within-person median among Tasks persons with >= 5 clips after dropping persons
                    whose within-person median is > 2x the median of all within-person medians ; Hassan's
                    across-video median )   [same-person, different-session spread is included via Hassan]
      different person (strong) : person205-to-X median > S in all 6 variants (the rank condition of the
                    legacy criterion only guarded against an extractor offset, which no longer applies)
      same person (strong)      : median <= S in all 6 variants AND X ranked 1st in all 6 with a gap to the 2nd
                    larger than the median within-person spread
      otherwise cannot tell.
    The legacy-criterion verdicts (identity_verdicts.csv) are kept for comparison.
Face geometry, frame selection and variants are those of hfad_rep_identity_face_body.py (imported).
Outputs: results/analysis_hfad_rep/identity/tasks_face_calibration.json, tasks_identity_verdicts.csv,
tasks_identity_verdicts.json (summary numbers only).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import hfad_rep_identity_face_body as fb  # noqa: E402

LM = ROOT / "data" / "landmarks"
TK = LM / "tasks"
OUT = ROOT / "results" / "analysis_hfad_rep" / "identity"


def complete_set():
    """Tasks files listed as ok + validated in the extractor's report (a file not yet in the report may be partial)."""
    ok = set()
    rep = TK / "_tasks_reextract_report.csv"
    for r in csv.DictReader(open(rep, encoding="utf-8")):
        if r["status"] == "ok" and r["validate"] == "ok":
            ok.add(Path(r["out"]).as_posix().split("data/landmarks/tasks/")[-1])
    return ok


def sources():
    pairs = list(csv.DictReader(open(ROOT / "configs/test_pairs_100.csv", encoding="utf-8")))
    gl = {r["hfad_gloss"]: r["word_id"] for r in pairs if r["hfad_gloss"]}
    sig = {r["word_id"]: r for r in csv.DictReader(open(ROOT / "results/analysis_m3/psl_signer_visual.csv", encoding="utf-8"))}
    for p in sorted((LM / "hfad_rep/person205_front").glob("*.npz")):
        yield {"ext": "tasks", "dataset": "person205", "person": "person205", "session": "", "clip": p.stem}, p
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


def main():
    need = complete_set()
    missing = [m["clip"] for m, p in sources() if m["ext"] == "tasks" and m["dataset"] != "person205"
               and m["clip"] not in need]
    if missing:
        print(f"NOT READY: {len(missing)} Tasks files not yet complete, e.g. {missing[:5]}")
        sys.exit(2)
    acc = fb.FaceAcc()
    for k, (meta, path) in enumerate(sources()):
        lm, m = fb.load(path)
        w, h = int(m.get("width") or 640), int(m.get("height") or 480)
        acc.add({**meta, "w": w, "h": h}, lm, w, h)
        if k % 200 == 0:
            print(k, meta["ext"], meta["dataset"], flush=True)
    rows = acc.rows
    cal, verdict_rows, thr_all = {}, {}, {}
    for s, d in fb.VARIANTS:
        key = f"{s}{d}d"
        idx = [i for i, r in enumerate(rows) if key in r["means"]]
        M, _ = fb.gpa(np.stack([rows[i]["means"][key] for i in idx]))
        V = M.reshape(len(idx), -1)
        sq = (V ** 2).sum(1)
        Dm = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * V @ V.T, 0)) * 100
        meta = [rows[i] for i in idx]
        ext = np.array([r["ext"] for r in meta])
        per = np.array([r["person"] for r in meta])
        clip = np.array([r["clip"] for r in meta])
        dset = np.array([r["dataset"] for r in meta])
        # ---- 1a same video, two extractors
        pos = {(c, e): i for i, (c, e) in enumerate(zip(clip, ext))}
        same_video = defaultdict(list)
        for (c, e), i in pos.items():
            if e == "legacy" and (c, "tasks") in pos:
                same_video[dset[i]].append(Dm[i, pos[(c, "tasks")]])
        res = {"same_video_legacy_vs_tasks": {k: fb.q(v) for k, v in same_video.items()},
               "same_video_all": fb.q(np.concatenate(list(same_video.values())))}

        def within(e, p):
            ix = np.where((ext == e) & (per == p))[0]
            return Dm[np.ix_(ix, ix)][np.triu_indices(len(ix), 1)] if len(ix) >= 2 else np.array([])
        res["same_person_diff_clip_legacy"] = {p: fb.q(within("legacy", p)) for p in ("hfad", "hassan", "dict:woman_A")}
        res["same_person_diff_clip_tasks"] = {p: fb.q(within("tasks", p)) for p in ("hfad", "hassan", "dict:woman_A", "person205")}
        # person-level offset: mean legacy face vs mean Tasks face of the same person, vs split-half floor
        off = {}
        for p in ("hfad", "hassan", "dict:woman_A", "dict:man_young"):
            a = fb.normalise(M[(ext == "legacy") & (per == p)].mean(0))
            b = fb.normalise(M[(ext == "tasks") & (per == p)].mean(0))
            off[p] = round(float(np.linalg.norm(fb.align_to(b, a) - a) * 100), 3)
        res["person_mean_offset_legacy_vs_tasks"] = off
        # different people within one extractor (dictionary clusters >= 3 clips), for scale
        for e in ("legacy", "tasks"):
            dp = []
            ps = [p for p in set(per[dset == "dictionary"]) if ((per == p) & (ext == e)).sum() >= 3]
            for a_ in range(len(ps)):
                for b_ in range(a_ + 1, len(ps)):
                    ia, ib = np.where((ext == e) & (per == ps[a_]))[0], np.where((ext == e) & (per == ps[b_]))[0]
                    dp.append(float(np.median(Dm[np.ix_(ia, ib)])))
            res[f"diff_person_pair_medians_dictionary_{e}"] = fb.q(dp)
        # ---- 1b person205 vs Tasks candidates, Tasks-only population
        T = ext == "tasks"
        persons = sorted(set(per[T]))
        ix = {p: np.where(T & (per == p))[0] for p in persons}
        i205 = ix["person205"]
        med = {p: float(np.median(Dm[np.ix_(i205, ix[p])])) for p in persons if p != "person205"}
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
                        "within_median": round(wm, 3)}
        res["person205_to_tasks_candidates"] = {p: {"clips": int(len(ix[p])), "median": round(med[p], 3),
                                                    "rank": 1 + order.index(p)} for p in order}
        # person205 vs the LEGACY version of the same candidates, same variant (shows the old cross-extractor gap)
        L = ext == "legacy"
        res["person205_to_legacy_candidates"] = {
            p: round(float(np.median(Dm[np.ix_(i205, np.where(L & (per == p))[0])])), 3)
            for p in ("hfad", "hassan", "dict:woman_A", "dict:woman_glasses", "dict:woman_purple", "dict:boy_child")
            if (L & (per == p)).any()}
        for p in order:
            vr = verdict_rows.setdefault(p, {"candidate": p, "clips": int(len(ix[p])), "diff_ok": True, "same_ok": True})
            vr[f"{key}_median"], vr[f"{key}_rank"] = round(med[p], 3), 1 + order.index(p)
            vr["diff_ok"] &= med[p] > S
            vr["same_ok"] &= med[p] <= S and order[0] == p and gap > wm
        cal[key] = res
        print(key, "same-video", res["same_video_all"]["p50"], "offsets", off, "S", round(S, 3), flush=True)
    out_rows = []
    for p, vr in verdict_rows.items():
        v = ("different person (strong evidence)" if vr.pop("diff_ok") else
             "same person (strong evidence)" if vr.pop("same_ok", False) else "cannot tell")
        vr.pop("same_ok", None)
        out_rows.append({**vr, "verdict_same_extractor": v})
    out_rows.sort(key=lambda r: r["full3d_rank"])
    with open(OUT / "tasks_identity_verdicts.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        wr.writeheader()
        wr.writerows(out_rows)
    (OUT / "tasks_face_calibration.json").write_text(json.dumps(cal, indent=1))
    (OUT / "tasks_identity_verdicts.json").write_text(json.dumps(
        {"thresholds": thr_all, "verdicts": {r["candidate"]: r["verdict_same_extractor"] for r in out_rows}}, indent=1))
    for r in out_rows:
        print(f"{r['candidate']:26s} clips={r['clips']:3d} {r['verdict_same_extractor']}  "
              + " ".join(f"{k.split('_')[0]}={r[k]}/{r[k.replace('median', 'rank')]}" for k in r if k.endswith("_median")))


if __name__ == "__main__":
    main()
