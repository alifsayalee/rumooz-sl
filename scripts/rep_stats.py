r"""Frozen scorer of the plan docs/ml/HFAD_REP_PLAN.md, both stages, from the Kaggle grid's own runs (arms, test
sets, counted sets, floors: scripts/rep_common.py).

    .venv\Scripts\python -I scripts\rep_stats.py --grid <kernel output>\results\rep_grid [--console <log>]
    .venv\Scripts\python -I scripts\rep_stats.py --freeze-lines      # every line the plan's Addendum 1 needs

Refuses unless Addendum 1 exists and every frozen hash matches (rep_common.check_frozen). Then:
- Leak guard by (test set, full relative path) on the frozen lists; every run trained on exactly its frozen list
  (clip-name multiset, counts, extra_train_hash; run JSONs store names only, and person205 / HFAD-old / Tasks files
  share names); rep / rep_t are never scored on p205 / p205_cut (those cells are dropped and listed).
- Test sets (twins share file names, so names alone prove nothing): every run's recorded test-set hash is the frozen
  test list's (extra sets; hfad through the run's data_hash, which covers the HFAD files); every prediction row's word
  and, where recorded, start / end frame equal the frozen row's; the exact clip set and count; and the top-1 / top-5
  the run recorded in its JSON equal what its logits file gives (so a run's files cannot be swapped between twin
  sets). Two runs with byte-identical logits for one test set are refused (a copied run).
- Every expected file is checked up front (clean refusal); unexpected run files are listed in the report. All runs
  share training / loader / selection settings, environment, data, code and test sets; non-finite logits are
  refused; ties are counted.
- Reproduction gates (plan §7): ctrl, dup, pair seeds 0-5 vs the Spreadthesign run's saved logits on hfad, hassan,
  paksign. Exact -> "reproduction exact". Not exact but training clips, class order, settings, list hash, data hash
  and code commit as frozen -> "reproduction approximate" (largest logit difference, share of clips with an identical
  top-5) and the analysis goes on. A list hash or a setting differs -> stop.
- Stage 1 (plan §4, ctrl runs): Q1 (delta = mean over HFAD and Hassan of RR(Tasks) - RR(legacy), paired by clip; SE =
  crossed bootstrap + var / 6, no floor; two-sided at 1.645 SE; detectable size 2.49 SE), Q2 (levels on p205, p205_cut,
  hfad, hfad_t with bootstrap intervals; gaps), the per-word p205 table and hand presence per test set.
- Stage 2 (plan §6): Q3 (rep - dup) and Q5 (rep_t - dup_t) on Hassan + PakSign (resp. Hassan-T + PakSign) with the
  summary floors 0.000420 / 0.000522, HELPED / HURT need both sets; HFAD / HFAD-T reported separately ("same dictionary
  as the added signer"); Q4 (pair_t - pair) table and group means; the role decision; also reported: rep - ctrl, Q3 per
  PakSign person, top-1 share on PakSign's 11 words, d by same-sign flag and by one- / two-handed word.
Writes results/analysis_hfad_rep/REP.md, levels.csv, rep_results.json. Values are RR (0-1).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rep_common as rc  # noqa: E402

PAK = {Path(r["npz_path"]).name: r for r in rc.read_rows("configs/paksign_test.csv")}
PAK_WORDS = sorted({r["word_id"] for r in PAK.values()})
PAK_SIGNERS = sorted({r["signer"] for r in PAK.values()})
METRICS = ("rr", "top1", "top5", "t11", "pak11", "tie")
ALLOWED_TRAIN = ("psl_dictionary/", f"{rc.TASKS_DIR}/psl_dictionary/", f"{rc.P205_DIR}/")
SAME_DICT = "same dictionary as the added signer"


def select_col(col: str, default: str) -> dict[str, str]:
    return {r["word_id"]: (r.get(col) or default) for r in rc.read_rows(rc.SELECT)}


def subsets(t: str) -> dict[str, set[str]]:
    if t in rc.P205_TESTS:   # person205's clean subset: the words flagged same against the dictionary (Stage 0)
        return {"clean": {w for w, f in select_col("same_sign", rc.SAME_SIGN_DEFAULT).items() if f == rc.P205_CLEAN_FLAG}}
    src = rc.TEST_SETS[t][1]
    if not src:
        return {}
    d = json.loads((ROOT / src).read_text(encoding="utf-8"))
    return {k: {str(w) for w in v} for k, v in d.items() if isinstance(v, list)}


# ---------------------------------------------------------------------------------------------- per-clip metrics

def clip_metrics(pred_csv: Path, logits_npy: Path, classes: list[str]) -> dict:
    """npz name -> {"word", "rr", "top1", "top5", "t11", "pak11", "tie", "top5ids"} (rows of pred_csv, logits in the same
    order). rr = 1 / rank of the true word among all classes; rr, top1, top5 and t11 alike count a tie for the model;
    t11 = top-1 among PakSign's 11 words (PakSign words only); pak11 = the top-1 guess is one of those 11 words; tie =
    another word has exactly the true word's logit. Also (not metrics): "start" / "end" as the prediction file records
    them (None without such columns) and "top1_strict" / "top5_strict" (ties against the model), for load_grid's
    checks. Refuses non-finite logits (a NaN row would rank first)."""
    lg = np.load(logits_npy, allow_pickle=False)
    if not np.isfinite(lg).all():
        raise SystemExit(f"refusing to score: {Path(logits_npy).name} has {int((~np.isfinite(lg)).sum())} "
                         f"non-finite logits")
    with open(pred_csv, encoding="utf-8") as f:
        rs = list(csv.DictReader(f))
    if lg.ndim != 2 or len(rs) != len(lg) or lg.shape[1] != len(classes):
        raise SystemExit(f"refusing to score: {Path(pred_csv).name} has {len(rs)} rows, logits {lg.shape}")
    cid = {c: i for i, c in enumerate(classes)}
    w11 = np.array([cid[w] for w in PAK_WORDS if w in cid])
    s11 = set(w11.tolist())
    out = {}
    for r, z in zip(rs, lg):
        y = cid[r["word_id"]]
        rank = int((z > z[y]).sum()) + 1
        strict = rank + int((z == z[y]).sum()) - 1
        out[r["npz"]] = {"word": r["word_id"], "rr": 1.0 / rank, "top1": float(rank == 1), "top5": float(rank <= 5),
                         "t11": float(int((z[w11] > z[y]).sum()) == 0) if r["word_id"] in PAK_WORDS else float("nan"),
                         "pak11": float(int(np.argmax(z)) in s11), "tie": float(int((z == z[y]).sum()) > 1),
                         "start": r.get("start_frame"), "end": r.get("end_frame"),
                         "top1_strict": float(strict == 1), "top5_strict": float(strict <= 5)}
    if len(out) != len(rs):
        raise SystemExit(f"refusing to score: {pred_csv} repeats clip names")
    return out


def stack(per_seed: list[dict]) -> dict:
    names = sorted(per_seed[0])
    if any(sorted(d) != names for d in per_seed):
        raise SystemExit("refusing to score: the seeds scored different clips")
    return {"names": names, "words": [per_seed[0][n]["word"] for n in names],
            **{k: np.array([[d[n][k] for n in names] for d in per_seed]) for k in METRICS}}


# ---------------------------------------------------------------------------------------------- statistics

class Index:
    """Per test set: word index (into the 100 classes) and PakSign person index of each clip; the crossed bootstrap
    draws (N_BOOT replicates, seed 0; each: the 100 word ids with replacement, then PakSign's 5 people), the same draws
    for every test set and contrast (Spreadthesign plan §6)."""

    def __init__(self, R: dict, classes: list[str]):
        self.wid = {w: i for i, w in enumerate(classes)}
        self.nw, self.np = len(classes), len(PAK_SIGNERS)
        self.words, self.names, self.w, self.p = {}, {}, {}, {}
        for arm in R.values():
            for t, x in arm.items():
                if t in self.words:
                    if x["names"] != self.names[t]:
                        raise SystemExit(f"refusing to score: arms scored different {t} clips")
                    continue
                self.words[t], self.names[t] = x["words"], x["names"]
                self.w[t] = np.array([self.wid[w] for w in x["words"]])
                self.p[t] = np.array([PAK_SIGNERS.index(PAK[n]["signer"]) if t == "paksign" else 0 for n in x["names"]])
        rng = np.random.default_rng(rc.BOOT_SEED)
        self.cw, self.cp = np.empty((rc.N_BOOT, self.nw)), np.empty((rc.N_BOOT, self.np))
        for b in range(rc.N_BOOT):
            self.cw[b] = np.bincount(rng.integers(0, self.nw, self.nw), minlength=self.nw)
            self.cp[b] = np.bincount(rng.integers(0, self.np, self.np), minlength=self.np)

    def agg(self, t: str, v: np.ndarray, keep: np.ndarray | None = None, boot: bool = False) -> np.ndarray:
        """Test-set value of per-clip values v (plan §3): mean over clips; PakSign: mean over people of their means over
        words of the cell means. With the word / person counts of each replicate (boot) or all ones."""
        w, p = self.w[t], self.p[t]
        if keep is not None:
            v, w, p = v[keep], w[keep], p[keep]
        cw = self.cw if boot else np.ones((1, self.nw))
        cp = self.cp if boot else np.ones((1, self.np))
        with np.errstate(invalid="ignore", divide="ignore"):
            if t != "paksign":
                return (cw @ np.bincount(w, weights=v, minlength=self.nw)) / (cw @ np.bincount(w, minlength=self.nw))
            s, n = np.zeros((self.np, self.nw)), np.zeros((self.np, self.nw))
            np.add.at(s, (p, w), v)
            np.add.at(n, (p, w), 1)
            m = ((s / np.maximum(n, 1)) @ cw.T) / ((n > 0).astype(float) @ cw.T)
            ok = np.isfinite(m)
            return (cp.T * np.where(ok, m, 0)).sum(0) / (cp.T * ok).sum(0)

    def keep(self, t: str, word_ok=None, person: str | None = None, subset: set | None = None) -> np.ndarray:
        k = np.ones(len(self.words[t]), bool)
        if word_ok is not None:
            k &= np.array([bool(word_ok(w)) for w in self.words[t]], bool)
        if person is not None:
            k &= np.array([PAK[n]["signer"] == person for n in self.names[t]]) if t == "paksign" else np.zeros_like(k)
        if subset is not None:
            k &= np.array([w in subset for w in self.words[t]], bool)
        return k


def difference(I: Index, items: list[tuple], floor: float | None) -> dict:
    """Generic paired difference. items: (label, test A, values A (seeds x clips), test B, values B, keep or None); per
    item d = agg(A) - agg(B), seeds averaged per clip (paired by seed and, through the shared word counts, by word).
    Summary = mean of the items. SE = sqrt(SE_boot^2 + seed term); seed term: summary max(var, floor) / S (floor None:
    var / S), items var / S (never a floor)."""
    out = {"t": {}}
    boots, seed_d = [], []
    for label, ta, A, tb, B, k in items:
        if k is not None and not k.any():
            continue
        S = A.shape[0]
        d = float(I.agg(ta, A.mean(0), k)[0] - I.agg(tb, B.mean(0), k)[0])
        bt = I.agg(ta, A.mean(0), k, boot=True) - I.agg(tb, B.mean(0), k, boot=True)
        ds = np.array([float(I.agg(ta, A[s], k)[0] - I.agg(tb, B[s], k)[0]) for s in range(S)])
        sv = float(np.var(ds, ddof=1))
        se_b = float(np.nanstd(bt))
        out["t"][label] = {"d": d, "se_boot": se_b, "seed_var": sv, "d_s": ds.tolist(),
                           "se": float(np.sqrt(se_b ** 2 + sv / S)), "n_undefined": int(np.isnan(bt).sum())}
        boots.append(bt)
        seed_d.append(ds)
    if not boots:
        raise SystemExit("nothing to compare")
    S = len(seed_d[0])
    bs, ds = np.mean(boots, axis=0), np.mean(seed_d, axis=0)
    var = float(np.var(ds, ddof=1))
    s2 = (var if floor is None else max(var, floor)) / S
    se_b = float(np.nanstd(bs))
    out.update(d=float(np.mean([x["d"] for x in out["t"].values()])), se_boot=se_b, seed_var=var, d_s=ds.tolist(),
               se=float(np.sqrt(se_b ** 2 + s2)), floor=floor, n_undefined=int(np.isnan(bs).sum()), tests=list(out["t"]))
    return out


def arm_contrast(R: dict, I: Index, a: str, b: str, tests, metric: str = "rr", floor: float | None = None,
                 keep: dict | None = None) -> dict:
    c = difference(I, [(t, t, R[a][t][metric], t, R[b][t][metric], (keep or {}).get(t)) for t in tests], floor)
    c.update(a=a, b=b, metric=metric)
    return c


def decide(c: dict) -> str:
    """Plan §6 (Q3, Q5): HELPED if d > 1.645 SE, d_t > 0 in BOTH counted sets and neither has d_t < -1.645 SE_t;
    HURT mirrored; otherwise UNCLEAR."""
    d, se, t = c["d"], c["se"], list(c["t"].values())
    if d > rc.Z * se and all(x["d"] > 0 for x in t) and not any(x["d"] < -rc.Z * x["se"] for x in t):
        return "HELPED"
    if d < -rc.Z * se and all(x["d"] < 0 for x in t) and not any(x["d"] > rc.Z * x["se"] for x in t):
        return "HURT"
    return "UNCLEAR"


def lines(c: dict, sym: str = "d") -> list[str]:
    fl = f"{c['seed_var']:.6f}" if c.get("floor") is None else f"max({c['seed_var']:.6f}, {c['floor']})"
    L = [f"- {sym} = **{c['d']:+.4f}** (SE {c['se']:.4f} = sqrt(boot {c['se_boot']:.4f}^2 + seed {fl} / 6); "
         f"threshold 1.645 SE = {rc.Z * c['se']:.4f}; reliably detected: {rc.POWER_K * c['se']:.4f})", "",
         f"| test set | {sym}_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |", "|---|---|---|---|---|---|---|"]
    for t, x in c["t"].items():
        L.append(f"| {t} | {x['d']:+.4f} | {x['se_boot']:.4f} | {x['seed_var']:.6f} | {x['se']:.4f} | "
                 f"{rc.Z * x['se']:.4f} | " + ", ".join(f"{v:+.3f}" for v in x["d_s"]) + " |")
    L.append(f"| **summary** | {c['d']:+.4f} | {c['se_boot']:.4f} | {c['seed_var']:.6f} | {c['se']:.4f} | "
             f"{rc.Z * c['se']:.4f} | " + ", ".join(f"{v:+.3f}" for v in c["d_s"]) + " |")
    if c["n_undefined"]:
        L.append(f"\n({c['n_undefined']} of {rc.N_BOOT} replicates drew no clip of some test set and are left out)")
    return L


def level(I: Index, R: dict, arm: str, t: str, m: str, sub: set | None = None) -> float:
    if t not in R[arm]:
        return float("nan")
    k = I.keep(t, subset=sub) if sub else None
    return float(I.agg(t, R[arm][t][m].mean(0), k)[0])


def fmt(v, nd: int = 4) -> str:
    return "-" if v is None or v != v else f"{v:.{nd}f}"


def ties(R: dict) -> dict:
    return {"rows": int(sum(x["tie"].size for a in R.values() for x in a.values())),
            "ties": int(sum(x["tie"].sum() for a in R.values() for x in a.values()))}


# ---------------------------------------------------------------------------------------------- lists and runs

def dictionary_takes() -> list[dict]:
    """The grid's 2-shot dictionary draw (the same for every seed, asserted by st_make_sets.py): the distinct rows of
    configs/st_pair.csv (take 1 + take 2; the 9 deduplicated words: take 1 once)."""
    seen, out = set(), []
    for r in rc.read_rows("configs/st_pair.csv"):
        k = (r["npz_path"], r["start_frame"], r["end_frame"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def expected_train(arm: str) -> list[str]:
    main = dictionary_takes() if rc.shots(arm) == 2 else []
    return [rc.rel_npz(r["npz_path"]) for r in main] + rc.list_paths(arm)


def check_lists() -> None:
    """Leak guard by (test set, full relative path), plan §7: no training clip of an arm is a clip of a test set that
    arm is scored on; training clips come only from the dictionary (legacy or Tasks) and person205; person205 only in
    rep / rep_t; every test set has exactly its stated number of clips, without repeats."""
    tp = rc.test_paths()
    for t, ps in tp.items():
        if len(ps) != rc.EXPECTED_N[t] or len(set(ps)) != len(ps):
            raise SystemExit(f"refusing to score: test set {t} lists {len(ps)} clips ({len(set(ps))} distinct), "
                             f"the plan says {rc.EXPECTED_N[t]}")
    for arm in rc.ARMS:
        exp = expected_train(arm)
        for t in rc.scored_tests(arm):
            leaked = sorted(set(exp) & set(tp[t]))
            if leaked:
                raise SystemExit(f"refusing to score: {arm} trains on {len(leaked)} {t} test clips: {leaked[:3]}")
        other = [p for p in exp if not p.startswith(ALLOWED_TRAIN)]
        if other:
            raise SystemExit(f"refusing to score: {arm} trains on clips outside the dictionary / person205: {other[:3]}")
        if any(p.startswith(rc.P205_DIR + "/") for p in exp) != (arm in rc.TRAINS_ON_P205):
            raise SystemExit(f"refusing to score: {arm}'s person205 training clips disagree with TRAINS_ON_P205")


def _sizes_from_manifest(path: Path) -> dict[str, int]:
    if not Path(path).is_file():
        return {}
    man = json.loads(Path(path).read_text(encoding="utf-8"))
    return {f["path"]: int(f["size"]) for f in man.get("files", []) if "size" in f}


def pairs_csv_hash(name: str, csv_bytes: bytes, name_sizes: list[tuple[str, int]]) -> str:
    """rumooz_ml.extra_train.load_extra_train's hash of a kind-pairs_csv list (via extra_tests.load_test_set)."""
    h = hashlib.sha1(csv_bytes)
    for n, size in name_sizes:
        h.update(f"{n}:{size};".encode())
    o = hashlib.sha1(f"{name}:pairs_csv".encode())
    o.update(h.hexdigest()[:12].encode())
    return o.hexdigest()[:12]


def list_hashes(arm: str, lm_root: Path = rc.LANDMARKS, kaggle_manifest: Path = rc.KAGGLE_LM_MANIFEST) -> set[str]:
    """The extra_train_hash values the frozen list of `arm` can give (as st_stats.list_hashes): the CSV with LF or CRLF
    line ends; npz sizes of the local files or, for the legacy dictionary files, of the Kaggle landmark copy
    (rumooz-psl-landmarks stores them face-stripped; person205 and Tasks files reach Kaggle unchanged)."""
    _, name, rel = rc.ARMS[arm]
    raw = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
    paths = rc.list_paths(arm)
    local = {p: (Path(lm_root) / p).stat().st_size for p in paths if (Path(lm_root) / p).is_file()}
    missing = [p for p in paths if p not in local]
    if missing:
        raise SystemExit(f"refusing to score: {len(missing)} npz of {rel} missing under {lm_root} (first {missing[0]})")
    kag = _sizes_from_manifest(kaggle_manifest)
    return {pairs_csv_hash(name, body, [(Path(p).name, sizes[p]) for p in paths])
            for body in (raw, raw.replace(b"\n", b"\r\n")) for sizes in (local, {p: kag.get(p, local[p]) for p in paths})}


def _body(rel: str, crlf: bool) -> bytes:
    b = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
    return b.replace(b"\n", b"\r\n") if crlf else b


def _size_fns(lm_root: Path, kaggle_manifest: Path):
    kag = _sizes_from_manifest(kaggle_manifest)

    def loc(p):
        f = Path(lm_root) / p
        if not f.is_file():
            raise SystemExit(f"refusing to score: {p} missing under {lm_root} (needed for the frozen hashes)")
        return f.stat().st_size
    return loc, (lambda p: kag[p] if p in kag else loc(p))


def test_hash_candidates(lm_root: Path = rc.LANDMARKS, kaggle_manifest: Path = rc.KAGGLE_LM_MANIFEST) -> dict:
    """{extra test set: the hashes rumooz_ml.extra_tests.load_test_set gives its frozen list}: sha1(CSV bytes +
    "<npz name>:<size>;" per clip)[:12], CSV LF or CRLF, local or Kaggle sizes. Reproduces the real Spreadthesign
    run's recorded hassan / paksign hashes (CRLF, local sizes; tests/test_rep.py)."""
    out = {}
    for t in rc.TESTS[1:]:
        paths = rc.test_paths()[t]
        cands = set()
        for crlf in (False, True):
            for size in _size_fns(lm_root, kaggle_manifest):
                h = hashlib.sha1(_body(rc.TEST_SETS[t][0], crlf))
                for q in paths:
                    h.update(f"{Path(q).name}:{size(q)};".encode())
                cands.add(h.hexdigest()[:12])
        out[t] = cands
    return out


def data_hash_candidates(lm_root: Path = rc.LANDMARKS, kaggle_manifest: Path = rc.KAGGLE_LM_MANIFEST) -> set[str]:
    """The data_hash scripts/train_grid.py gives the grid's data (the main test set hfad among it): sha1 over
    "<name>:<size>;" of every dictionary / HFAD npz of the pairs CSV and of the extra variants, then the bytes of the
    pairs CSV, the subsets JSON and the split overrides, then the selection switches. Candidates: each of the three
    files LF or CRLF, local or Kaggle (face-stripped) sizes. Reproduces the real Spreadthesign run's 8f9ea3ffc3cc
    (tests/test_rep.py), so it ties hfad's files to the frozen state the way the test-set hash ties the others."""
    import itertools

    import yaml

    g = yaml.safe_load(rc.GRID_YAML.read_text(encoding="utf-8"))
    files = [g["paths"]["pairs_csv"], g["paths"]["subsets_json"], g["data"]["split_overrides"]]
    sel = {"dedupe_duplicate_takes": bool(g["data"]["dedupe_duplicate_takes"]), "extra_variants": g["data"]["extra_variants"]}
    npz = []
    for r in rc.read_rows(files[0]):
        npz += [rc.raw_to_rel(r["psl_path"])] + ([rc.raw_to_rel(r["hfad_path"])] if r.get("hfad_path") else [])
    npz += [r["npz_path"] for r in rc.read_rows(g["data"]["extra_variants_csv"])]
    out = set()
    for crlf in itertools.product((False, True), repeat=len(files)):
        for size in _size_fns(lm_root, kaggle_manifest):
            h = hashlib.sha1()
            for q in npz:
                h.update(f"{Path(q).name}:{size(q)};".encode())
            for f, c in zip(files, crlf):
                h.update(_body(f, c))
            out.add(hashlib.sha1((h.hexdigest()[:12] + json.dumps(sel, sort_keys=True)).encode()).hexdigest()[:12])
    return out


def json_metric_problems(rec: dict, t: str, m: dict) -> list[str]:
    """The top-1 / top-5 / clip count a run recorded for test set t (train.run_one's JSON) against what its logits file
    gives (m = clip_metrics): ties may fall either way in the run's own count, nothing else may differ."""
    pre = "" if t == "hfad" else f"_{t}"
    bad = []
    if rec.get(f"n_test{pre}") != len(m):
        bad.append(f"n_test{pre} {rec.get(f'n_test{pre}')} vs {len(m)} clips in the file")
    for k in ("top1", "top5"):
        v = rec.get(f"{k}{pre}")
        lo, hi = sum(x[f"{k}_strict"] for x in m.values()), sum(x[k] for x in m.values())
        if v is None or not (lo - 1e-3 <= float(v) * len(m) <= hi + 1e-3):   # the run's value is a float32 mean
            bad.append(f"{k}{pre} {v} vs {lo / len(m):.4f}-{hi / len(m):.4f} from the logits file")
    return bad


SAME = ("train_cfg", "loader_cfg", "select_kw", "env", "data_hash", "git_commit", "config_file", "eval_pad",
        "extra_test_sets")


def settings(rec: dict) -> dict:
    spec = {k: v for k, v in (rec.get("spec") or {}).items() if k != "extra_train"}
    return {**{k: rec.get(k) for k in SAME}, "spec": spec}


def check_run(rec: dict, arm: str, seed: int, ckpt: str, hashes: dict[str, set[str]], ts_hashes: dict,
              dh_cands: set[str]) -> None:
    st = rc.stem(arm, seed)
    if (rec.get("condition"), str(rec.get("shots")), rec.get("seed")) != (arm, str(rc.shots(arm)), seed):
        raise SystemExit(f"refusing to score: {st}.json is run {rec.get('condition')} {rec.get('shots')} {rec.get('seed')}")
    if (rec.get("spec") or {}).get("ckpt") != ckpt:
        raise SystemExit(f"refusing to score: {st} used checkpoint {(rec.get('spec') or {}).get('ckpt')}, grid {ckpt}")
    exp = expected_train(arm)
    names, want = Counter(c.split("#")[0] for c in rec.get("train_clips", [])), Counter(Path(p).name for p in exp)
    if names != want:
        raise SystemExit(f"refusing to score: {st} trained on clips other than its frozen lists (extra: "
                         f"{sorted(names - want)[:3]}, missing: {sorted(want - names)[:3]})")
    if rec.get("n_train") != len(exp):
        raise SystemExit(f"refusing to score: {st} n_train {rec.get('n_train')}, expected {len(exp)}")
    n_main = len(dictionary_takes()) if rc.shots(arm) == 2 else 0
    if rc.ARMS[arm][1]:
        got = (rec.get("extra_train_name"), rec.get("n_train_main"), rec.get("n_extra_train"))
        want_c = (rc.ARMS[arm][1], n_main, len(rc.list_paths(arm)))
        if got != want_c:
            raise SystemExit(f"refusing to score: {st} extra list / counts {got}, expected {want_c}")
        if rec.get("extra_train_hash") not in hashes[arm]:
            raise SystemExit(f"refusing to score: {st} extra_train_hash {rec.get('extra_train_hash')} is not the "
                             f"frozen {rc.ARMS[arm][2]}'s {sorted(hashes[arm])}")
    elif "extra_train_name" in rec:
        raise SystemExit(f"refusing to score: {st} has an extra list {rec['extra_train_name']}")
    xt = rec.get("extra_test_sets") or {}
    for t in rc.TESTS[1:]:
        if (xt.get(t) or {}).get("n_clips") != rc.EXPECTED_N[t]:
            raise SystemExit(f"refusing to score: {st} loaded {(xt.get(t) or {}).get('n_clips')} {t} clips, "
                             f"the plan says {rc.EXPECTED_N[t]}")
        if (xt.get(t) or {}).get("hash") not in ts_hashes[t]:
            raise SystemExit(f"refusing to score: {st} recorded {t} test-set hash {(xt.get(t) or {}).get('hash')}, not "
                             f"the frozen {rc.TEST_SETS[t][0]}'s {sorted(ts_hashes[t])}")
    if rec.get("data_hash") not in dh_cands:
        raise SystemExit(f"refusing to score: {st} data_hash {rec.get('data_hash')} is not the frozen data's "
                         f"{sorted(dh_cands)} (the dictionary and hfad files)")


RUN_FILE = re.compile(r"__shots-\d+__seed-\d+")


def expected_files() -> list[str]:
    return [f"{rc.stem(a, s)}{x}" for a in rc.ARMS for s in rc.SEEDS
            for x in (".json", *[f"{rc.SUFFIX[t]}__{k}" for t in rc.scored_tests(a) for k in ("pred.csv", "logits.npy")])]


def unexpected_files(grid: Path) -> list[str]:
    """Run files in the grid folder that no rule reads (e.g. a seed 6), listed in the report; model files and the
    dropped p205 / p205_cut cells of rep / rep_t are expected."""
    want = set(expected_files())
    drop = {f"{rc.stem(a, s)}{rc.SUFFIX[t]}__{k}" for a in rc.TRAINS_ON_P205 for s in rc.SEEDS for t in rc.P205_TESTS
            for k in ("pred.csv", "logits.npy")}
    return sorted(p.name for p in Path(grid).iterdir() if p.is_file() and RUN_FILE.search(p.name)
                  and p.name not in want and p.name not in drop and not p.name.endswith("__model.pt"))


def load_grid(grid: Path, ckpt: str, hashes: dict, ts_hashes: dict, dh_cands: set[str]) -> tuple[dict, list[str], dict]:
    """-> ({arm: {test: stacked metrics}}, class order, {arm: [dropped test sets]}). Checks every run and file."""
    missing = [f for f in expected_files() if not (grid / f).is_file()]
    if missing:
        raise SystemExit(f"refusing to score: {len(missing)} expected files missing in {grid}: {missing[:5]}")
    frozen = {t: {Path(r["npz_path"]).name: r for r in rc.test_rows(t)} for t in rc.TESTS}
    R, classes, first, dropped, seen = {}, None, None, {}, {}
    for arm in rc.ARMS:
        per = {t: [] for t in rc.scored_tests(arm)}
        for s in rc.SEEDS:
            st = rc.stem(arm, s)
            rec = json.loads((grid / f"{st}.json").read_text(encoding="utf-8"))
            check_run(rec, arm, s, ckpt, hashes, ts_hashes, dh_cands)
            first = first or (st, settings(rec))
            if settings(rec) != first[1]:
                diff = [k for k, v in settings(rec).items() if v != first[1][k]]
                raise SystemExit(f"refusing to score: {st} differs from {first[0]} in {diff}")
            classes = classes or rec["class_order"]
            if rec["class_order"] != classes or len(classes) != 100:
                raise SystemExit(f"refusing to score: {st} has another class order")
            for t in rc.TESTS:
                lf = grid / f"{st}{rc.SUFFIX[t]}__logits.npy"
                if t not in per:
                    if lf.is_file():
                        dropped.setdefault(arm, set()).add(t)
                    continue
                m = clip_metrics(grid / f"{st}{rc.SUFFIX[t]}__pred.csv", lf, classes)
                if set(m) != set(frozen[t]) or len(m) != rc.EXPECTED_N[t]:
                    raise SystemExit(f"refusing to score: {st} scored {len(m)} {t} clips, not the frozen "
                                     f"{rc.EXPECTED_N[t]}")
                for n, x in m.items():
                    fr = frozen[t][n]
                    if x["word"] != fr["word_id"]:
                        raise SystemExit(f"refusing to score: {st} {t} clip {n} has word {x['word']}, the frozen list "
                                         f"{fr['word_id']}")
                    if x["start"] is not None and (str(x["start"]).strip(), str(x["end"]).strip()) != \
                            (str(fr.get("start_frame") or "").strip(), str(fr.get("end_frame") or "").strip()):
                        raise SystemExit(f"refusing to score: {st} {t} clip {n} is frames {x['start']}-{x['end']}, the "
                                         f"frozen list {fr.get('start_frame')}-{fr.get('end_frame')}")
                bad = json_metric_problems(rec, t, m)
                if bad:
                    raise SystemExit(f"refusing to score: {st} {t}: its logits file does not give what the run "
                                     f"recorded ({bad[0]}); files of another test set or run?")
                h = hashlib.sha256(lf.read_bytes()).hexdigest()
                if (t, h) in seen:
                    raise SystemExit(f"refusing to score: {st} and {seen[(t, h)]} have byte-identical {t} logits "
                                     f"(a copied run)")
                seen[(t, h)] = st
                per[t].append(m)
        R[arm] = {t: stack(v) for t, v in per.items()}
    return R, classes, {a: sorted(v) for a, v in dropped.items()}


def _top5(lg: np.ndarray) -> np.ndarray:
    return np.argsort(-lg, axis=1, kind="stable")[:, :5]


def reproduction(grid: Path, ref_grid: Path, frozen: dict[str, str] | None) -> tuple[str, list[str], dict]:
    """plan §7: ctrl, dup, pair seeds 0-5 vs the Spreadthesign run. -> ("exact" | "approximate" | "fail", lines, stats).
    exact: bit-identical logits and clip order on hfad, hassan, paksign and the same training clips, class order and
    settings (the list hashes are checked against the frozen lists in check_run). approximate: logits differ but the
    rest holds, the data hash equals the reference run's and the code commit is as frozen
    (rep_common.code_commit_problems; frozen=None skips it, tests only). Otherwise fail."""
    L, eq_all, hard, dh_diff, max_diff, top5_same, top5_n = [], True, [], [], 0.0, 0, 0
    commits = set()
    for arm in rc.REPRO_ARMS:
        for s in rc.SEEDS:
            st = rc.stem(arm, s)
            a, b = grid / st, Path(ref_grid) / f"{arm}__shots-{rc.ST_SHOTS[arm]}__seed-{s}"
            need = [Path(f"{b}{x}") for x in (".json", *[f"{rc.SUFFIX[t]}__{k}" for t in rc.LEGACY_TESTS
                                                         for k in ("pred.csv", "logits.npy")])]
            if any(not p.is_file() for p in need):
                hard.append(f"{st}: reference file {next(p for p in need if not p.is_file())} not found")
                continue
            ja, jb = (json.loads(Path(f"{x}.json").read_text(encoding="utf-8")) for x in (a, b))
            commits.add(ja.get("git_commit"))
            # the list hash is checked against the frozen list (check_run: LF / CRLF, local / Kaggle sizes), so here
            # only what the reference run itself fixes: training clips, class order, settings
            same = {"train clips": ja["train_clips"] == jb["train_clips"], "class order": ja["class_order"] == jb["class_order"],
                    **{k: ja.get(k) == jb.get(k) for k in ("train_cfg", "loader_cfg", "select_kw")}}
            bad = [k for k, v in same.items() if not v]
            if bad:
                hard.append(f"{st}: {bad} differ from the reference run")
            if ja.get("data_hash") != jb.get("data_hash"):
                dh_diff.append(f"{st}: data hash {ja.get('data_hash')} vs the reference's {jb.get('data_hash')}")
            diffs, eq = [], True
            for t in rc.LEGACY_TESTS:
                la = np.load(f"{a}{rc.SUFFIX[t]}__logits.npy", allow_pickle=False)
                lb = np.load(f"{b}{rc.SUFFIX[t]}__logits.npy", allow_pickle=False)
                na, nb = ([r["npz"] for r in csv.DictReader(open(f"{x}{rc.SUFFIX[t]}__pred.csv", encoding="utf-8"))]
                          for x in (a, b))
                if la.shape != lb.shape or na != nb:
                    hard.append(f"{st}: {t} clips differ from the reference run")
                    eq = False
                    continue
                d = float(np.abs(la.astype(np.float64) - lb.astype(np.float64)).max()) if la.size else 0.0
                max_diff = max(max_diff, d)
                top5_same += int((_top5(la) == _top5(lb)).all(1).sum())
                top5_n += len(la)
                eq &= bool(np.array_equal(la, lb))
                diffs.append(f"{t} max |diff| {d:.3g}")
            eq_all &= eq
            L.append(f"- {st}: " + ("identical" if eq and not bad else "logits differ" if not bad else
                                    "DIFFERENT: " + ", ".join(bad)) + f" ({'; '.join(diffs)})")
    stats = {"max_abs_diff": max_diff, "top5_identical_share": top5_same / top5_n if top5_n else float("nan")}
    if hard:
        return "fail", L + [f"- STOP: {h}" for h in hard], stats
    if eq_all:
        return "exact", L + [f"- note: {d}" for d in dh_diff], stats
    if dh_diff:
        return "fail", L + [f"- STOP (logits differ and): {d}" for d in dh_diff], stats
    if frozen is not None:
        probs = [p for c in sorted(commits) for p in rc.code_commit_problems(c, frozen)]
        if probs:
            return "fail", L + [f"- STOP: {p}" for p in probs], stats
    return "approximate", L, stats


# ---------------------------------------------------------------------------------------------- analysis

def run(grid: Path, out: Path, ref_grid: Path = rc.ST_REF_GRID, console: Path | None = None, check_freeze: bool = True,
        lm_root: Path = rc.LANDMARKS, kaggle_manifest: Path = rc.KAGGLE_LM_MANIFEST, presence: dict | None = None,
        test_lm_root: Path = rc.LANDMARKS, test_kaggle_manifest: Path = rc.KAGGLE_LM_MANIFEST) -> dict:
    """check_freeze=False is for the tests on fake grids only (no Addendum 1, no code-commit check); `presence`
    (hand presence per test set) is computed from the frozen test files when None. lm_root / kaggle_manifest give the
    list hashes, test_lm_root / test_kaggle_manifest the test-set and data hashes (tests: fake lists, real test files)."""
    frozen = rc.check_frozen(console=console)["files"] if check_freeze else None
    grid = Path(grid)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = rc.grid_checkpoint()
    check_lists()
    hashes = {a: list_hashes(a, lm_root, kaggle_manifest) for a in rc.ARMS if rc.ARMS[a][1]}
    R, classes, dropped = load_grid(grid, ckpt, hashes, test_hash_candidates(test_lm_root, test_kaggle_manifest),
                                    data_hash_candidates(test_lm_root, test_kaggle_manifest))
    extra = unexpected_files(grid)
    L = ["# HFAD replication plan: results (docs/ml/HFAD_REP_PLAN.md)", "",
         f"Grid: `{grid}`; checkpoint J (`{ckpt}`). Values are RR (0-1) or shares; seeds 0-5 averaged per clip; "
         f"PakSign: mean over its 5 people of their cell-weighted means.", "",
         "Leak guard: no list clip is a clip of a test set its arm is scored on (test set, full relative path); every "
         "run trained on exactly its frozen list (names, counts, extra_train_hash) and scored exactly the frozen clips "
         "of every test set.", f"rep / rep_t are never scored on p205 / p205_cut: cells dropped "
                               f"{dropped or 'none (no such files)'}.",
         f"Unexpected run files in the grid folder (not read by any rule): {extra or 'none'}.", ""]
    status, rl, rs = reproduction(grid, ref_grid, frozen)
    L += [f"## Reproduction gates (ctrl, dup, pair seeds 0-5 vs `{ref_grid}`): **reproduction {status}**", ""] + rl
    if status == "approximate":
        L += ["", f"Logits are not bit-identical; list hashes, settings, data hash and code commit are as frozen, so the "
                  f"analysis goes on with this grid's own contrasts (plan §7). Largest logit difference "
                  f"{rs['max_abs_diff']:.3g}; clips with an identical top-5: {rs['top5_identical_share']:.1%}."]
    if status == "fail":
        (out / "REP.md").write_text("\n".join(L + ["", "**STOPPED: a reproduction gate failed on a list hash, a "
                                                       "setting or the code (plan §9).**"]) + "\n", encoding="utf-8")
        raise SystemExit(f"a reproduction gate failed: see {out / 'REP.md'}")
    I = Index(R, classes)
    res = {"reproduction": status, "reproduction_stats": rs, "dropped": dropped, "ties": ties(R),
           "unexpected_files": extra}

    # ------------------------------------------------------------------ Stage 1 (ctrl)
    C = R[rc.STAGE1_ARM]
    for ta, tb in list(rc.Q1_PAIRS) + [("p205_cut", "p205")]:
        if C[ta]["names"] != C[tb]["names"]:
            raise SystemExit(f"refusing to score: {ta} and {tb} are not the same clips")
    q1 = difference(I, [(tl, tt, C[tt]["rr"], tl, C[tl]["rr"], None) for tt, tl in rc.Q1_PAIRS], floor=None)
    v1 = ("the Tasks extractor costs accuracy" if q1["d"] < -rc.Z * q1["se"] else
          "the Tasks extractor gains accuracy" if q1["d"] > rc.Z * q1["se"] else "no clear extractor effect")
    L += ["", "# Stage 1: person205 as a TEST signer (the grid's ctrl runs, never trained on person205)", "",
          "## Q1 (primary): the extractor alone, delta = RR(Tasks points) - RR(legacy points), same clips", ""]
    L += lines(q1, "delta")
    L += ["", f"**Q1: {v1}**" + (f" (not \"no effect\": the smallest effect this test reliably detects is "
                                 f"{rc.POWER_K * q1['se']:.4f} RR)" if v1.startswith("no clear") else "")]

    def interval(t):
        v = C[t]["rr"].mean(0)
        b = I.agg(t, v, boot=True)
        return float(I.agg(t, v)[0]), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))

    presence = presence if presence is not None else {t: rc.hand_presence(t, lm_root) for t in rc.TESTS}
    L += ["", "## Q2 (descriptive): the new recording, next to HFAD-old in both extractor versions", "",
          "| test set | points | RR | 95% interval (words) | top-1 | top-5 | clean top-1 |", "|---|---|---|---|---|---|---|"]
    lv1 = {}
    for t in ("p205", "p205_cut", "hfad_t", "hfad", "hassan_t", "hassan", "paksign"):
        m, lo, hi = interval(t)
        cl = subsets(t).get("clean")
        lv1[t] = {"rr": m, "lo": lo, "hi": hi, "top1": level(I, R, "ctrl", t, "top1"),
                  "top5": level(I, R, "ctrl", t, "top5"), "top1_clean": level(I, R, "ctrl", t, "top1", cl) if cl else None}
        L.append(f"| {t} | {rc.TEST_SETS[t][4]} | {m:.4f} | [{lo:.4f}, {hi:.4f}] | {lv1[t]['top1']:.4f} | "
                 f"{lv1[t]['top5']:.4f} | {fmt(lv1[t]['top1_clean'])} |")
    gaps = {name: difference(I, [("gap", ta, C[ta]["rr"], tb, C[tb]["rr"], None)], floor=None)
            for name, ta, tb in (("recording and person (p205 - hfad_t)", "p205", "hfad_t"),
                                 ("extractor (hfad_t - hfad)", "hfad_t", "hfad"),
                                 ("rest frames (p205_cut - p205)", "p205_cut", "p205"))}
    L += ["", "| gap | value | SE (words + seeds) |", "|---|---|---|"]
    L += [f"| {k} | {g['d']:+.4f} | {g['se']:.4f} |" for k, g in gaps.items()]
    L += ["", "No rule is attached to Q2. If Stage 0 finds person205 is HFAD-old's signer or a dictionary signer, p205 "
              "reads as \"new recording\", not \"unseen signer\" (plan §3)."]
    L += ["", "## Hand presence per test set (share of frames with the hand found; frozen test files, no model)", "",
          "| test set | clips | frames | left: all / rest / raised | right: all / rest / raised |", "|---|---|---|---|---|"]
    for t in rc.TESTS:
        h = presence[t]
        L.append(f"| {t} | {h['clips']} | {h['frames']['all']} | " + " / ".join(fmt(h[f'left_{k}'], 2) for k in
                 ("all", "rest", "raised")) + " | " + " / ".join(fmt(h[f'right_{k}'], 2) for k in ("all", "rest", "raised"))
                 + " |")
    flags, hands = select_col("same_sign", rc.SAME_SIGN_DEFAULT), select_col("hands", "")
    label = {r["word_id"]: r["english_label"] for r in rc.read_rows("configs/test_pairs_100.csv")}
    pw = [{"word_id": w, "npz": n, "mean_rr": float(C["p205"]["rr"][:, i].mean()),
           "median_rank": float(np.median(1.0 / C["p205"]["rr"][:, i])), "same_sign": flags.get(w, rc.SAME_SIGN_DEFAULT),
           "hands": hands.get(w, "")} for i, (n, w) in enumerate(zip(C["p205"]["names"], C["p205"]["words"]))]
    L += ["", "## Per word on p205 (rank of the true word among 100, median over seeds)", "",
          "| word | median rank | mean RR | same-sign flag | hands |", "|---|---|---|---|---|"]
    L += [f"| {label.get(r['word_id'], r['word_id'])} | {r['median_rank']:.1f} | {r['mean_rr']:.3f} | {r['same_sign']} | "
          f"{r['hands']} |" for r in sorted(pw, key=lambda r: (r["median_rank"], r["word_id"]))]
    res["stage1"] = {"q1": v1, "q1_contrast": q1, "levels": lv1, "gaps": gaps, "per_word_p205": pw,
                     "hand_presence": presence}

    # ------------------------------------------------------------------ Stage 2
    L += ["", "# Stage 2: person205 as a TRAINING signer", "",
          f"Counted test sets (plan §6): Q3 {list(rc.COUNTED['q3'])}, Q5 {list(rc.COUNTED['q5'])}. HFAD never counts: "
          f"hfad / hfad_t are reported separately, labelled \"{SAME_DICT}\"."]
    cols = [("q3 summary", "rr", None), ("q5 summary", "rr", None)]
    for t in rc.TESTS:
        cols += [(t, "rr", None), (t, "top1", None), (t, "top5", None)]
        if subsets(t).get("clean"):
            cols.append((t, "top1", "clean"))
        if t == "paksign":
            cols.append((t, "t11", None))
    lv = {}
    for a in rc.ARMS:
        lv[a] = {c: level(I, R, a, c[0], c[1], subsets(c[0]).get(c[2]) if c[2] else None)
                 for c in cols if not c[0].endswith("summary")}
        for q in ("q3", "q5"):
            lv[a][(f"{q} summary", "rr", None)] = float(np.mean([lv[a][(t, "rr", None)] for t in rc.COUNTED[q]]))
    head = [f"{t} {m}" + (f" {s}" if s else "") for t, m, s in cols]
    L += ["", "## Levels (optimistic: HFAD / Hassan reused ~26 times, PakSign 4)", "",
          "| arm | " + " | ".join(head) + " |", "|---|" + "---|" * len(cols)]
    L += [f"| {a} | " + " | ".join(fmt(lv[a][c]) for c in cols) + " |" for a in rc.ARMS]
    with open(out / "levels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", *[h.replace(" ", "_") for h in head]])
        for a in rc.ARMS:
            w.writerow([a, *["" if lv[a][c] != lv[a][c] else round(lv[a][c], 6) for c in cols]])
    L += ["", f"Rows where another word has exactly the true word's logit (a tie counts for the model): "
              f"{res['ties']['ties']} of {res['ties']['rows']}"]

    for q in ("q3", "q5"):
        a, b = rc.CONTRASTS[q]
        c = arm_contrast(R, I, a, b, rc.COUNTED[q], floor=rc.FLOOR[q])
        v = decide(c)
        sep = arm_contrast(R, I, a, b, [rc.SEPARATE[q]])["t"][rc.SEPARATE[q]]
        L += ["", f"## {q.upper()}: d = {a} - {b} on {list(rc.COUNTED[q])} (RR)", ""] + lines(c)
        L += ["", f"- {rc.SEPARATE[q]} ({SAME_DICT}; no part in any rule): d_t {sep['d']:+.4f}, SE_t {sep['se']:.4f}"]
        L += ["", f"**{q.upper()}: {v}**" + (" (UNCLEAR is not \"no effect\"; plan §6 states it as the likely outcome)"
                                             if v == "UNCLEAR" else "")]
        res[q], res[f"{q}_contrast"], res[f"{q}_{rc.SEPARATE[q]}"] = v, c, sep

    f_all = arm_contrast(R, I, "pair_t", "pair", rc.TESTS)
    g_t = arm_contrast(R, I, "pair_t", "pair", rc.Q4_TASKS_GROUP)
    g_o = arm_contrast(R, I, "pair_t", "pair", rc.Q4_OLD_GROUP)
    helps, costs = g_t["d"] > rc.Z * g_t["se"], g_o["d"] < -rc.Z * g_o["se"]
    L += ["", "## Q4 (secondary, a table): f = pair_t - pair (RR; SE_t = bootstrap + var / 6)", "",
          "| test set | f_t | SE_t | 1.645 SE_t |", "|---|---|---|---|"]
    L += [f"| {t} | {x['d']:+.4f} | {x['se']:.4f} | {rc.Z * x['se']:.4f} |" for t, x in f_all["t"].items()]
    L += ["", f"- Tasks group {list(rc.Q4_TASKS_GROUP)}: mean f {g_t['d']:+.4f} (SE {g_t['se']:.4f}, no floor) -> "
              + ("**Training on Tasks points helps reading Tasks points**" if helps else "no clear help on Tasks points"),
          f"- Old group {list(rc.Q4_OLD_GROUP)}: mean f {g_o['d']:+.4f} (SE {g_o['se']:.4f}, no floor) -> "
              + ("**Training on Tasks points costs on the old points**" if costs else "no clear cost on the old points"),
          "- The extractor used in the product is a team decision; Q1 and Q4 only inform it."]
    res.update(q4_table=f_all, q4_tasks_group=g_t, q4_old_group=g_o, q4_helps_tasks=helps, q4_costs_old=costs)

    harm = {}
    for t in rc.COUNTED["q3"]:
        x = arm_contrast(R, I, "rep", "ctrl", [t], metric="top1")["t"][t]
        harm[t] = {"d": x["d"], "se": x["se"], "harm": x["d"] < -rc.Z * x["se"]}
    joins = res["q3"] == "HELPED" and not any(h["harm"] for h in harm.values())
    L += ["", "## Role decision for person205 (plan §6)", "", f"- Q3 = {res['q3']}; Q5 = {res['q5']} (Q5 cannot admit "
          f"him on its own" + ("; recorded as a lead for the next design" if res["q5"] == "HELPED" and res["q3"] != "HELPED"
                               else "") + ")"]
    L += [f"- {t} all-words top-1, rep - ctrl: {h['d']:+.4f} (harm below {-rc.Z * h['se']:+.4f})"
          + (" **HARM**" if h["harm"] else "") for t, h in harm.items()]
    L += [f"- **{'person205 joins the training recipe' if joins else 'person205 stays a TEST signer (kept out of the product training)'}**",
          "- Either way Stage 1 stands as the current model's score on person205."]
    res.update(role="training" if joins else "test", harm_top1=harm)

    tot = arm_contrast(R, I, "rep", "ctrl", rc.COUNTED["q3"], floor=rc.FLOOR["q3"])
    L += ["", "## Also reported (descriptive, not decisive)", "", "### rep - ctrl (the practical total effect, RR)", ""]
    L += lines(tot)
    L += ["", "### Q3 per person (RR): Hassan and each PakSign person; Q5 alongside", "",
          "| person | rep - dup | rep_t - dup_t |", "|---|---|---|"]
    per_person = {}
    for lab, t3, t5, p in [("Hassan", "hassan", "hassan_t", None)] + [(p, "paksign", "paksign", p) for p in PAK_SIGNERS]:
        k3, k5 = (I.keep(t3, person=p), I.keep(t5, person=p)) if p else (None, None)
        d3 = float(I.agg(t3, R["rep"][t3]["rr"].mean(0) - R["dup"][t3]["rr"].mean(0), k3)[0])
        d5 = float(I.agg(t5, R["rep_t"][t5]["rr"].mean(0) - R["dup_t"][t5]["rr"].mean(0), k5)[0])
        per_person[lab] = {"q3": d3, "q5": d5}
        L.append(f"| {lab} | {d3:+.4f} | {d5:+.4f} |")
    L += ["", "### Share of top-1 guesses on PakSign's 11 words, per arm and test set", "",
          "| arm | " + " | ".join(rc.TESTS) + " |", "|---|" + "---|" * len(rc.TESTS)]
    L += [f"| {a} | " + " | ".join(fmt(float(R[a][t]["pak11"].mean()), 3) if t in R[a] else "-" for t in rc.TESTS) + " |"
          for a in rc.ARMS]
    L.append("| (true share of those words) | " + " | ".join(f"{np.mean([w in PAK_WORDS for w in I.words[t]]):.3f}"
                                                           for t in rc.TESTS) + " |")
    splits = {}
    for col, vals in (("same_sign", flags), ("hands", hands)):
        L += ["", f"### d by the true word's `{col}` (RR; per counted test set and their mean)", "",
              "| " + col + " | contrast | words | " + " | ".join(sorted(set(rc.COUNTED['q3']) | set(rc.COUNTED['q5'])))
              + " | mean of counted |", "|---|---|---|" + "---|" * (len(set(rc.COUNTED['q3']) | set(rc.COUNTED['q5'])) + 1)]
        for fl in sorted(set(vals.values())):
            for q in ("q3", "q5"):
                a, b = rc.CONTRASTS[q]
                row = {}
                for t in sorted(set(rc.COUNTED["q3"]) | set(rc.COUNTED["q5"])):
                    k = I.keep(t, word_ok=lambda w, fl=fl: vals.get(w) == fl)
                    row[t] = (float(I.agg(t, R[a][t]["rr"].mean(0) - R[b][t]["rr"].mean(0), k)[0])
                              if t in rc.COUNTED[q] and k.any() else float("nan"))
                mean = float(np.nanmean([row[t] for t in rc.COUNTED[q]])) if any(
                    row[t] == row[t] for t in rc.COUNTED[q]) else float("nan")
                splits[f"{col}={fl} {q}"] = {**row, "mean": mean}
                L.append(f"| {fl} | {a} - {b} | {sum(v == fl for v in vals.values())} | "
                         + " | ".join(fmt(row[t]) for t in sorted(row)) + f" | {fmt(mean)} |")
    res.update(rep_minus_ctrl=tot, per_person=per_person, splits=splits,
               levels={a: {" ".join(x for x in c if x): v for c, v in lv[a].items()} for a in rc.ARMS})
    (out / "rep_results.json").write_text(json.dumps(res, indent=1, default=lambda o: None), encoding="utf-8")
    (out / "REP.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", help="the kernel output's results/rep_grid folder")
    ap.add_argument("--ref-grid", default=str(rc.ST_REF_GRID), help="the Spreadthesign run's st_grid folder")
    ap.add_argument("--console", help="fine-tuning console log (only if Addendum 1 freezes a checkpoint)")
    ap.add_argument("--out", default=str(rc.OUT))
    ap.add_argument("--freeze-lines", action="store_true", help="print the Addendum 1 lines (plan §7) and exit")
    a = ap.parse_args(argv)
    if a.freeze_lines:
        print("\n".join(rc.freeze_lines()))
        return
    if not a.grid:
        ap.error("--grid is required")
    run(Path(a.grid), Path(a.out), Path(a.ref_grid), Path(a.console) if a.console else None)


if __name__ == "__main__":
    main()
