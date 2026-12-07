"""Matching test (PSL_SENTENCE_PLAN.md, Addendum 61): does "find the nearest dictionary video" with a frozen encoder
read dictionary-only words better than the trained output layer? Analysis only: no training, no download, CPU.

    .venv\\Scripts\\python -I scripts\\analysis\\psl_match_test.py

Encoders (frozen, files as they are):
  E1 = P0_pre            (250 ASL + 262 ISL single signs; never saw a PSL clip)  -> all question sets
  E2 = X1_p0_ALL_27658   (the demo model; trained on HFAD)                       -> PakSign and WLPSL only
Dictionary side: the dictionary clips X1_p0_HFAD3 trained on (y2_pack.y22_plan_from_columns, source of the row).
Questions: Q1 = the HFAD clips of the words whose only training person is the dictionary signer (1,218 clips,
375 words); side sets PakSign (1,081) and WLPSL (208), the lists of stage X.1.
Vector of a clip: mean of the encoder's output steps inside the sign range (y_data.sign_range) = "sign" (MAIN);
"whole" = mean over all steps; "+mirror" = the better of the clip and its left-right mirror counts.
Added before the first run (not in Addendum 61, not read by the rule): "sign, centred" = the mean dictionary vector
is taken away from every vector before the cosine.
Answer: the word of the most alike dictionary clip (cosine; a word counts with its best clip), among ALL words that
have a dictionary clip. Per-clip rows stay local (data/qc/match, git-ignored); only counts go to results/.
"""
import argparse
import gc
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))
PACKS = {"points": "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz",
         "extra": "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz",
         "k_points": "kaggle_upload/psl_sent_k/dataset/psl_sent_k_points_v1.npz"}
ENC = {"E1_P0_pre": "results/kaggle_alifsayali_rumooz-psl-sent-p/psl_sent_p_runs/P0_pre/model.pt",
       "E2_X1_p0_ALL": "results/kaggle_alifsayali_rumooz-psl-sent-x/psl_sent_x_runs/X1_p0_ALL_27658/model.pt"}
DEC_HFAD3 = "results/psl_sent_x_official/X1_p0_HFAD3_27658/decoded.jsonl"
DEC_ALL = "results/kaggle_alifsayali_rumooz-psl-sent-x/psl_sent_x_runs/X1_p0_ALL_27658/decoded.jsonl"
HFAD = ("hfad_m1", "person205", "person255")
VERSIONS = ("sign", "whole", "sign+mirror", "whole+mirror", "sign, centred", "sign+mirror, centred")
MAIN = "sign"


def load_encoder(path):
    import torch
    from rumooz_ml.psl_sent.model import SignCTC
    d = torch.load(path, map_location="cpu", weights_only=True)
    kw = dict(d["model_kwargs"])
    n = kw.pop("n_signs", len(d["tokens"]))
    model = SignCTC(n, **kw)
    model.load_state_dict(d["state_dict"], strict=True)
    model.eval()
    return model, len(d["tokens"])


def vectors(model, seq, lo, hi):
    """-> (sign, whole): two (256,) means of the encoder's output steps."""
    import torch
    from rumooz_ml.psl_sent.features import to_features
    feats = to_features(seq)
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(feats))[None]
        h, ol = model.encoder(x, torch.tensor([len(feats)]))
    h = h[0, :int(ol[0])].numpy().astype(np.float64)
    a, b = (lo + 1) // 2, min(hi // 2, len(h) - 1)          # output step j sits on input frame 2 j
    part = h[a:b + 1] if b >= a else h
    return part.mean(0), h.mean(0)


def encode_all(models, todo, mirror):
    """todo: list of (pack, key). -> {enc: {key: (4 or 2, 256) array}} rows: sign, whole[, sign mirrored, whole mirrored]."""
    from rumooz_ml.psl_sent.compose import aug_mirror
    from rumooz_ml.psl_sent.pack import PointsPack, prepare
    from rumooz_ml.psl_sent.y_data import sign_range
    out = {e: {} for e in models}
    for pk in PACKS:
        keys = [k for p, k in todo if p == pk]
        if not keys:
            continue
        pack = PointsPack(str(ROOT / PACKS[pk]))
        t0 = time.time()
        for i, key in enumerate(keys):
            c = prepare(pack.raw(key))
            lo, hi = sign_range(c)
            ms = aug_mirror(c.seq) if mirror else None
            for e, m in models.items():
                v = list(vectors(m, c.seq, lo, hi))
                if mirror:
                    v += list(vectors(m, ms, lo, hi))
                out[e][key] = np.stack(v)
            if (i + 1) % 1000 == 0:
                print(f"   {pk}: {i + 1} of {len(keys)} clips, {time.time() - t0:.0f} s", flush=True)
        del pack
        gc.collect()
    return out


def encode_cached(folder, tag, models, todo, mirror):
    """encode_all with a local file per encoder (data/qc/match, git-ignored); used again when the clip list is the same."""
    folder.mkdir(parents=True, exist_ok=True)
    keys = [k for _, k in todo]
    out = {}
    for e in models:
        f = folder / f"vec_{tag}_{e}.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as d:
                if list(d["key"]) == keys:
                    out[e] = dict(zip(keys, d["vec"]))
    if out:
        print(f"   vectors of '{tag}' read from {folder} for {sorted(out)}")
    missing = {e: m for e, m in models.items() if e not in out}
    if missing:
        new = encode_all(missing, todo, mirror)
        for e in missing:
            np.savez(folder / f"vec_{tag}_{e}.npz", key=np.array(keys), vec=np.stack([new[e][k] for k in keys]))
        out.update(new)
    return out


def rel(p) -> str:
    p = Path(p).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def word_scores(q, g, starts):
    """q (n, d), g (m, d) sorted by word, starts of each word -> (n, W) best cosine per word."""
    return np.maximum.reduceat(unit(q) @ unit(g).T, starts, axis=1)


def ranks_of(scores, ref):
    """place (1 = first) of each row's reference word; ref -1 (no dictionary clip) -> 0."""
    r = np.zeros(len(ref), dtype=int)
    ok = ref >= 0
    s = scores[ok]
    own = s[np.arange(len(s)), ref[ok]]
    r[ok] = (s > own[:, None]).sum(1) + 1
    return r


def tally(r):
    n = len(r)
    return {"clips": int(n), "top1": int((r == 1).sum()), "top5": int(((r >= 1) & (r <= 5)).sum()),
            "top1_pct": round(float((r == 1).mean() * 100), 2), "top5_pct": round(float(((r >= 1) & (r <= 5)).mean() * 100), 2),
            "no_dictionary_clip": int((r == 0).sum()),
            "median_place": float(np.median(r[r > 0])) if (r > 0).any() else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/analysis_match/match.json"))
    ap.add_argument("--rows", default=str(ROOT / "data/qc/match"))
    ap.add_argument("--enrol", action="store_true",
                    help="also the enrolment test of Addendum 62 (-> results/analysis_match/match_enrol.json)")
    ap.add_argument("--enc", action="append", default=[],
                    help="NAME=model.pt of another frozen encoder that never saw PSL (stage Z); used on every set. "
                         "Give another --out with it (the first result file is not rewritten).")
    a = ap.parse_args()
    enc_paths = dict(ENC)
    for item in a.enc:
        n, path = item.split("=", 1)
        if n in enc_paths or n.startswith("E2"):
            raise SystemExit(f"encoder name {n!r} is taken")
        enc_paths[n] = path
    import y2_pack as P
    plan, tests = P.y22_plan_from_columns()
    print("a training row looks like", {k: v for k, v in plan["train"][0].items()})
    people = defaultdict(set)
    for r in plan["train"]:
        people[r["token"]].add(r["person"])
    drows = [r for r in plan["train"] if r["person"] == "psl_dict"]
    print("dictionary rows by source and pack:", Counter((r["source"], r["pack"]) for r in drows))
    words = sorted({r["token"] for r in drows})
    widx = {w: i for i, w in enumerate(words)}
    drows.sort(key=lambda r: (widx[r["token"]], r["key"]))
    g_word = np.array([widx[r["token"]] for r in drows])
    starts = np.flatnonzero(np.r_[True, g_word[1:] != g_word[:-1]])
    assert len(starts) == len(words)
    q1 = [it for it in tests["heldout"] if people.get(it["ref"]) == {"psl_dict"}]
    q1_words = sorted({it["ref"] for it in q1})
    print(f"dictionary side: {len(drows)} clips of {len(words)} words | Q1: {len(q1)} HFAD clips of {len(q1_words)} words "
          f"| PakSign {len(tests['paksign'])} | WLPSL {len(tests['wlpsl'])}")
    sets = {"Q1_hfad_dictionary_only": q1, "paksign": tests["paksign"], "wlpsl": tests["wlpsl"]}

    base = {}
    for name, path in (("hfad3", DEC_HFAD3), ("all", DEC_ALL)):
        base[name] = {}
        for line in open(ROOT / path, encoding="utf-8"):
            r = json.loads(line)
            base[name][(r["test"], r["id"])] = (int(r["rank"]), int(r.get("n_train_people", -1)))

    models = {}
    for e, p in enc_paths.items():
        models[e], n = load_encoder(p if Path(p).is_absolute() else ROOT / p)
        print(f"{e}: loaded, {n} outputs (not used: only the encoder)")
    t0 = time.time()
    print("encoding the dictionary side ...", flush=True)
    gal = encode_cached(Path(a.rows), "dict", models, [(r["pack"], r["key"]) for r in drows], mirror=False)
    print("encoding the questions ...", flush=True)
    qtodo = []
    seen = set()
    for items in sets.values():
        for it in items:
            if it["id"] not in seen:
                seen.add(it["id"])
                qtodo.append((it["pack"], it["id"]))
    qv = encode_cached(Path(a.rows), "questions", models, qtodo, mirror=True)
    print(f"encoded in {time.time() - t0:.0f} s")

    res = {"dictionary_clips": len(drows), "dictionary_words": len(words), "versions": list(VERSIONS), "main": MAIN,
           "encoders": enc_paths, "sets": {}, "control": {}}
    rows_out = []

    def scores(e, items, version, g_sel=None, g_starts=None):
        """-> (n, W) best cosine per word for these question items in this version."""
        col = 0 if version.startswith("sign") else 1
        G = np.stack([gal[e][r["key"]][col] for r in drows])
        Q = np.stack([qv[e][it["id"]][col] for it in items])
        Qm = np.stack([qv[e][it["id"]][col + 2] for it in items])
        if "centred" in version:
            mu = G.mean(0)
            G, Q, Qm = G - mu, Q - mu, Qm - mu
        st = starts
        if g_sel is not None:
            G, st = G[g_sel], g_starts
        s = word_scores(Q, G, st)
        if "mirror" in version:
            s = np.maximum(s, word_scores(Qm, G, st))
        return s

    for sname, items in sets.items():
        ref = np.array([widx.get(it["ref"], -1) for it in items])
        bkey = "hfad3" if sname.startswith("Q1") else "all"
        tname = "heldout" if sname.startswith("Q1") else sname
        b = np.array([base[bkey][(tname, it["id"])] for it in items])
        one = b[:, 1] == 1
        block = {"clips": len(items), "words": len({it["ref"] for it in items}),
                 "trained_model": {"model": "X1_p0_HFAD3_27658" if bkey == "hfad3" else "X1_p0_ALL_27658",
                                   "top1": int((b[:, 0] == 1).sum()), "top5": int((b[:, 0] <= 5).sum()),
                                   "top1_pct": round(float((b[:, 0] == 1).mean() * 100), 2),
                                   "top5_pct": round(float((b[:, 0] <= 5).mean() * 100), 2),
                                   "one_training_person": {"clips": int(one.sum()), "top1": int((b[one, 0] == 1).sum())},
                                   "more_training_people": {"clips": int((~one).sum()), "top1": int((b[~one, 0] == 1).sum())}},
                 "matching": {}}
        for e in models:
            if e.startswith("E2") and sname.startswith("Q1"):
                continue                                          # E2 trained on the HFAD clips
            block["matching"][e] = {}
            for v in VERSIONS:
                r = ranks_of(scores(e, items, v), ref)
                t = tally(r)
                t["one_training_person"] = {"clips": int(one.sum()), "top1": int((r[one] == 1).sum())}
                t["more_training_people"] = {"clips": int((~one).sum()), "top1": int((r[~one] == 1).sum())}
                block["matching"][e][v] = t
                if v == MAIN:
                    for it, rk, bb in zip(items, r, b):
                        rows_out.append({"set": sname, "enc": e, "id": it["id"], "ref": it["ref"], "signer": it["signer"],
                                         "place_matching": int(rk), "place_trained": int(bb[0])})
        res["sets"][sname] = block
        tm = block["trained_model"]
        print(f"\n{sname}: {block['clips']} clips, {block['words']} words | trained model {tm['model']}: "
              f"{tm['top1']} right first ({tm['top1_pct']} %), {tm['top5']} in the first five ({tm['top5_pct']} %)")
        for e, vs in block["matching"].items():
            for v, t in vs.items():
                print(f"   {e:14s} {v:22s} right first {t['top1']:4d} ({t['top1_pct']:5.2f} %) | first five {t['top5']:4d} "
                      f"({t['top5_pct']:5.2f} %) | median place {t['median_place']} of {len(words)} | no dictionary clip "
                      f"{t['no_dictionary_clip']} | one-person words {t['one_training_person']['top1']}/"
                      f"{t['one_training_person']['clips']}, other {t['more_training_people']['top1']}/"
                      f"{t['more_training_people']['clips']}")

    # the fixed reading
    e1 = res["sets"]["Q1_hfad_dictionary_only"]["matching"]["E1_P0_pre"][MAIN]
    tm = res["sets"]["Q1_hfad_dictionary_only"]["trained_model"]
    diff = e1["top1_pct"] - tm["top1_pct"]
    reading = "matching helps" if diff >= 3 else "matching is worse" if diff <= -3 else "no difference"
    res["reading"] = {"matching_top1_pct": e1["top1_pct"], "trained_top1_pct": tm["top1_pct"], "difference_points": round(diff, 2),
                      "rule": "3 points or more up = helps; 3 or more down = worse; between = no difference", "reading": reading}
    print(f"\nREADING (fixed in Addendum 61): E1, '{MAIN}', Q1: {e1['top1']} of {e1['clips']} = {e1['top1_pct']} % against "
          f"{tm['top1']} of {tm['clips'] if 'clips' in tm else len(q1)} = {tm['top1_pct']} % -> {diff:+.2f} points -> {reading}")

    for e in models:
        if e in ENC:
            continue
        o = res["sets"]["Q1_hfad_dictionary_only"]["matching"][e][MAIN]
        print(f"   other encoder {e}, '{MAIN}', Q1: {o['top1']} of {o['clips']} = {o['top1_pct']} % "
              f"(first five {o['top5_pct']} %)")

    # control: Addendum 55's items (one clip per HFAD signer per word; 375 answers)
    hf = {sg: {} for sg in HFAD}
    for it in q1:
        hf[it["signer"]][it["ref"]] = it
    assert all(len(hf[sg]) == len(q1_words) for sg in HFAD), {sg: len(v) for sg, v in hf.items()}
    sel = np.flatnonzero(np.isin(g_word, [widx[w] for w in q1_words]))
    sub_word = g_word[sel]
    sub_starts = np.flatnonzero(np.r_[True, sub_word[1:] != sub_word[:-1]])
    order = [words[i] for i in sub_word[sub_starts]]
    assert order == q1_words
    refc = np.arange(len(q1_words))
    for e in [n for n in models if not n.startswith("E2")]:
        ctl = res["control"] if e == "E1_P0_pre" else res.setdefault("control_other_encoders", {}).setdefault(e, {})
        for v in ("sign", "sign+mirror", "sign, centred", "sign+mirror, centred"):
            col = 0
            d1 = d5 = h1 = h5 = 0
            nd = nh = 0
            for sg in HFAD:
                items = [hf[sg][w] for w in q1_words]
                r = ranks_of(scores(e, items, v, sel, sub_starts), refc)
                d1 += (r == 1).sum(); d5 += (r <= 5).sum(); nd += len(r)
                Q = np.stack([qv[e][it["id"]][col] for it in items])
                Qm = np.stack([qv[e][it["id"]][col + 2] for it in items])
                for sg2 in HFAD:
                    if sg2 == sg:
                        continue
                    G = np.stack([qv[e][hf[sg2][w]["id"]][col] for w in q1_words])
                    if "centred" in v:
                        mu = np.stack([gal[e][r_["key"]][col] for r_ in drows]).mean(0)
                        s = unit(Q - mu) @ unit(G - mu).T
                        sm = unit(Qm - mu) @ unit(G - mu).T
                    else:
                        s = unit(Q) @ unit(G).T
                        sm = unit(Qm) @ unit(G).T
                    if "mirror" in v:
                        s = np.maximum(s, sm)
                    r2 = ranks_of(s, refc)
                    h1 += (r2 == 1).sum(); h5 += (r2 <= 5).sum(); nh += len(r2)
            ctl[v] = {"answers": len(q1_words),
                                 "hfad_to_dictionary": {"n": int(nd), "top1_pct": round(d1 / nd * 100, 2), "top5_pct": round(d5 / nd * 100, 2)},
                                 "hfad_to_other_hfad": {"n": int(nh), "top1_pct": round(h1 / nh * 100, 2), "top5_pct": round(h5 / nh * 100, 2)}}
            c = ctl[v]
            print(f"control, {e}, {v:22s} among {len(q1_words)} answers: HFAD -> dictionary {c['hfad_to_dictionary']['top1_pct']} % "
                  f"(first five {c['hfad_to_dictionary']['top5_pct']} %) | HFAD -> another HFAD signer "
                  f"{c['hfad_to_other_hfad']['top1_pct']} % (first five {c['hfad_to_other_hfad']['top5_pct']} %)")
    res["control"]["landmark_distance_addendum_55"] = {"hfad_to_dictionary": {"top1_pct": 6.4, "top5_pct": 16.4},
                                                       "hfad_to_other_hfad": {"top1_pct": 38.4, "top5_pct": 61.2}}
    print("control, plain landmark distance (Addendum 55): HFAD -> dictionary 6.4 % (16.4 %) | HFAD -> another HFAD signer "
          "38.4 % (61.2 %)")

    if a.enrol:
        for e in [n for n in models if not n.startswith("E2")]:
            name = "match_enrol.json" if e == "E1_P0_pre" else f"{Path(a.out).stem}_enrol_{e}.json"
            enrol(e, gal, qv, drows, q1, widx, starts, Path(a.out).with_name(name))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    rd = Path(a.rows)
    rd.mkdir(parents=True, exist_ok=True)
    with open(rd / "rows_main.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    print("wrote", rel(out), "and local rows", rel(rd / "rows_main.jsonl"))
    return 0


def enrol(e, gal, qv, drows, q1, widx, starts, out: Path) -> None:
    """Addendum 62, part 2: the dictionary's clips of all words plus the Q1 clips of one (or two) other HFAD
    signers as examples; questions = the Q1 clips of the remaining signer; answers = all dictionary words."""
    by = {sg: [it for it in q1 if it["signer"] == sg] for sg in HFAD}
    doc = {"encoder": e, "answers": len(widx), "questions": len(q1), "versions": {}}
    for v in ("sign", "sign, centred"):
        G = np.stack([gal[e][r["key"]][0] for r in drows])
        mu = G.mean(0) if "centred" in v else np.zeros(G.shape[1])
        G = G - mu
        acc = {k: {"top1": 0, "top5": 0, "n": 0} for k in ("dictionary_alone", "one_teacher", "two_teachers")}
        pairs = {}

        def add(name, r):
            acc[name]["top1"] += int((r == 1).sum())
            acc[name]["top5"] += int((r <= 5).sum())
            acc[name]["n"] += int(len(r))

        for A in HFAD:
            QA = np.stack([qv[e][it["id"]][0] for it in by[A]]) - mu
            ref = np.array([widx[it["ref"]] for it in by[A]])
            sd = word_scores(QA, G, starts)
            add("dictionary_alone", ranks_of(sd, ref))
            with_b = []
            for B in HFAD:
                if B == A:
                    continue
                GB = np.stack([qv[e][it["id"]][0] for it in by[B]]) - mu
                wb = np.array([widx[it["ref"]] for it in by[B]])
                cos = unit(QA) @ unit(GB).T
                s = sd.copy()
                for j, w in enumerate(wb):
                    s[:, w] = np.maximum(s[:, w], cos[:, j])
                r = ranks_of(s, ref)
                add("one_teacher", r)
                pairs[f"{A}<-{B}"] = {"top1": int((r == 1).sum()), "top5": int((r <= 5).sum()), "n": int(len(r)),
                                      "examples": int(len(wb))}
                with_b.append(s)
            add("two_teachers", ranks_of(np.maximum(with_b[0], with_b[1]), ref))
        for k, c in acc.items():
            c["top1_pct"] = round(c["top1"] / c["n"] * 100, 2)
            c["top5_pct"] = round(c["top5"] / c["n"] * 100, 2)
            print(f"enrolment, {e}, {v:14s} {k:17s}: right first {c['top1']} of {c['n']} ({c['top1_pct']} %), first five "
                  f"{c['top5']} ({c['top5_pct']} %)")
        for k, c in pairs.items():
            print(f"      question <- teacher {k}: {c['top1']} of {c['n']} right first, {c['top5']} in the first five "
                  f"({c['examples']} example clips)")
        doc["versions"][v] = {**acc, "pairs": pairs}
    m = doc["versions"]["sign"]
    diff = m["one_teacher"]["top1_pct"] - m["dictionary_alone"]["top1_pct"]
    doc["reading"] = {"one_teacher_top1_pct": m["one_teacher"]["top1_pct"],
                      "dictionary_alone_top1_pct": m["dictionary_alone"]["top1_pct"], "difference_points": round(diff, 2),
                      "rule": "3 points or more up = an added example helps",
                      "reading": "an added example helps" if diff >= 3 else "no gain of 3 points"}
    print(f"READING (fixed in Addendum 62): one teacher {m['one_teacher']['top1_pct']} % against the dictionary alone "
          f"{m['dictionary_alone']['top1_pct']} % -> {diff:+.2f} points -> {doc['reading']['reading']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print("wrote", rel(out))


if __name__ == "__main__":
    sys.exit(main())
