r"""Frozen scorer of the plan docs/ml/ARM_AUG_PLAN.md (arms, test sets, rules: scripts/arm_common.py). Machinery
(per-clip metrics, crossed bootstrap, seed noise, SE) is scripts/rep_stats.py's, imported read-only.

    .venv\Scripts\python -I scripts\arm_stats.py --grid <kernel output>\results\arm_grid --console <log>
    .venv\Scripts\python -I scripts\arm_stats.py --freeze-lines      # every line the plan's Addendum 1 needs

Refuses unless: Addendum 1 exists (a heading LINE), lists every core file (rumooz_ml/*.py included) with its hash,
the plan text above it equals the frozen commit's, the checkpoint in the console log is the frozen one, and the PakSign
plan has its Addendum 8 pointing here; the working tree is clean, both plans are committed as on disk, HEAD and every
run's recorded code commit are clean commits at which every frozen file under scripts/, configs/, tests/, rumooz_ml/
has its frozen hash; and the output folder holds no earlier ARM.md (a grid is scored once). Then:
- Leak guard by (test set, full relative path): no training clip (copy or not) is a test clip; every shifted training
  copy is made from a dictionary TRAINING clip and every elbow test copy from its test clip; dup / arm_sym / arm_pak
  add the same clips (same words, frames, sources) and differ only in the path of the copy.
- Every run trained on exactly its frozen list (clip-name multiset, counts, extra_train_hash), scored exactly the frozen
  clips of every test set (count, words, frames, test-set hash, data hash), recorded top-1 / top-5 equal to its logits
  file; copied runs (byte-identical logits) and non-finite logits are refused; all runs share settings.
- Reproduction gates (plan §7): ctrl and dup seeds 0-5 vs the person205 grid's ctrl / dup on hfad, hassan, paksign,
  p205. Exact -> "reproduction exact"; not exact but training clips, class order, settings, data hash and code commit
  as frozen -> "reproduction approximate" (largest logit difference, share of clips with an identical top-5), the
  analysis goes on with this grid's own contrasts; otherwise stop.
- Q0 (mechanism, primary, HIGH dose): cost of the elbow step C = RR(set) - RR(set_elb) on hfad, hassan, p205;
  D = C(dup3) - C(arm_sym3) (difference of differences, paired by clip). If C(dup3) is not > 1.645 SE: UNCLEAR ("no
  clear cost of the elbow shift under dup3"); else REDUCED if D > 1.645 SE (label "partly reduced" if C(arm_sym3) >
  1.645 SE); else NOT REDUCED if C(arm_sym3) - 0.5 C(dup3) > 1.645 SE; else UNCLEAR. The low dose (arm_sym vs dup) is
  reported with the same quantities, no verdict; dose reading (descriptive): "dose-response consistent" if
  D(high) > D(low).
- Q1 (primary, product, HIGH dose): d = arm_sym3 - dup3 on paksign (seed floor 0.00077, also for Q2 / low dose). HELPED if d > 1.645 SE and the hassan + p205
  summary is not below -1.645 SE; HURT if d < -1.645 SE; else UNCLEAR. Low dose: quantities only. Q2: the rule for
  arm_pak - dup (supporting).
- Q3 (supporting): paksign_cut - paksign under ctrl and arm_sym3 (the other arms shown).
- Role rule: the augmentation joins the product recipe only if Q1 (high dose) = HELPED AND arm_sym3 - ctrl > 0 on
  paksign (point estimate).
- Also refuses unless the staged arm_data_manifest.csv's data rows are exactly the aug_arm files in use, each with the
  local file's RAW SHA-256 (real scoring only).
Writes results/analysis_arm_aug/ARM.md, arm_levels.csv, arm_results.json (aggregate numbers only).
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

import arm_common as ac  # noqa: E402
import rep_common as rc  # noqa: E402
import rep_stats as rs  # noqa: E402

PAK, PAK_WORDS, PAK_SIGNERS = rs.PAK, rs.PAK_WORDS, rs.PAK_SIGNERS
ALLOWED_TRAIN = ("psl_dictionary/", *[f"{ac.AUG_DIR}/{k}/psl_dictionary/" for k in ac.SHIFT_KINDS])
RUN_FILE = re.compile(r"__shots-\d+__seed-\d+")


def subsets(t: str) -> dict[str, set[str]]:
    src = ac.TEST_SETS[t][1]
    if not src:
        return {}
    d = json.loads((ROOT / src).read_text(encoding="utf-8"))
    return {k: {str(w) for w in v} for k, v in d.items() if isinstance(v, list)}


# ---------------------------------------------------------------------------------------------- statistics

class Index(rs.Index):
    """rep_stats.Index with PakSign's person aggregation for BOTH PakSign versions (paksign, paksign_cut)."""

    def __init__(self, R: dict, classes: list[str]):  # noqa: D107 (same draws as rep_stats.Index: seed 0, words, people)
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
                self.p[t] = np.array([PAK_SIGNERS.index(PAK[n]["signer"]) if t in ac.PAK_SETS else 0 for n in x["names"]])
        rng = np.random.default_rng(ac.BOOT_SEED)
        self.cw, self.cp = np.empty((ac.N_BOOT, self.nw)), np.empty((ac.N_BOOT, self.np))
        for b in range(ac.N_BOOT):
            self.cw[b] = np.bincount(rng.integers(0, self.nw, self.nw), minlength=self.nw)
            self.cp[b] = np.bincount(rng.integers(0, self.np, self.np), minlength=self.np)

    def agg(self, t: str, v: np.ndarray, keep: np.ndarray | None = None, boot: bool = False) -> np.ndarray:
        """Mean over clips (word-weighted by the replicate's word counts); PakSign versions: mean over people of their
        means over words of the cell means (plan §4, = rep_stats.Index.agg)."""
        if t not in ac.PAK_SETS:
            return super().agg(t, v, keep, boot)              # never "paksign" here: rep_stats' mean-over-clips branch
        w, p = self.w[t], self.p[t]
        if keep is not None:
            v, w, p = v[keep], w[keep], p[keep]
        cw = self.cw if boot else np.ones((1, self.nw))
        cp = self.cp if boot else np.ones((1, self.np))
        with np.errstate(invalid="ignore", divide="ignore"):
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
            k &= np.array([PAK[n]["signer"] == person for n in self.names[t]]) if t in ac.PAK_SETS else np.zeros_like(k)
        if subset is not None:
            k &= np.array([w in subset for w in self.words[t]], bool)
        return k


def contrast(R: dict, I: Index, a: str, b: str, tests, metric: str = "rr", floor: float | None = None) -> dict:
    c = rs.difference(I, [(t, t, R[a][t][metric], t, R[b][t][metric], None) for t in tests], floor)
    c.update(a=a, b=b, metric=metric)
    return c


def elbow_cost(R: dict, arm: str, t: str) -> np.ndarray:
    """(seeds x clips) RR(set) - RR(set_elb) for clean set t (same clips, same order: checked in run())."""
    return R[arm][t]["rr"] - R[arm][f"{t}_elb"]["rr"]


def q0(R: dict, I: Index, arm: str, base: str = "dup") -> dict:
    """Q0 for `arm` against `base`: C(base), C(arm), D = C(base) - C(arm), H = C(arm) - 0.5 C(base), verdict."""
    cb = rs.difference(I, [(t, t, elbow_cost(R, base, t), t, np.zeros_like(elbow_cost(R, base, t)), None)
                           for t in ac.Q0_SETS], floor=None)
    ca = rs.difference(I, [(t, t, elbow_cost(R, arm, t), t, np.zeros_like(elbow_cost(R, arm, t)), None)
                           for t in ac.Q0_SETS], floor=None)
    d = rs.difference(I, [(t, t, elbow_cost(R, base, t), t, elbow_cost(R, arm, t), None) for t in ac.Q0_SETS],
                      floor=ac.Q0_FLOOR)
    h = rs.difference(I, [(t, t, elbow_cost(R, arm, t), t, 0.5 * elbow_cost(R, base, t), None) for t in ac.Q0_SETS],
                      floor=None)
    cost_clear = cb["d"] > ac.Z * cb["se"]
    reason, label = "", ""
    if not cost_clear:                       # review M3: there must be a cost to reduce
        v, reason = "UNCLEAR", f"no clear cost of the elbow shift under {base}"
    elif d["d"] > ac.Z * d["se"]:
        v = "REDUCED"
        if ca["d"] > ac.Z * ca["se"]:
            label = "partly reduced"         # arm still keeps a clear cost
    elif h["d"] > ac.Z * h["se"]:
        v = "NOT REDUCED"
    else:
        v = "UNCLEAR"
    return {"verdict": v, "reason": reason, "label": label, "cost_base": cb, "cost_arm": ca, "D": d, "H": h,
            "arm": arm, "base": base}


def q0_text(q: dict) -> str:
    return q["verdict"] + (f" ({q['label']})" if q["label"] else "") + (f" ({q['reason']})" if q["reason"] else "")


def product_verdict(c: dict, harm: dict) -> str:
    """Q1 / Q2: HELPED if d > 1.645 SE on paksign and the hassan + p205 summary is not below -1.645 SE; HURT if
    d < -1.645 SE; otherwise UNCLEAR (plan §6)."""
    d, se = c["d"], c["se"]
    if d > ac.Z * se and not harm["d"] < -ac.Z * harm["se"]:
        return "HELPED"
    if d < -ac.Z * se:
        return "HURT"
    return "UNCLEAR"


def level(I: Index, R: dict, arm: str, t: str, m: str, sub: set | None = None) -> float:
    k = I.keep(t, subset=sub) if sub else None
    return float(I.agg(t, R[arm][t][m].mean(0), k)[0])


fmt = rs.fmt


# ---------------------------------------------------------------------------------------------- lists and runs

def check_lists() -> None:
    """Leak guard and list structure (plan §7). Raises SystemExit on any problem."""
    tp = ac.test_paths()
    for t, ps in tp.items():
        if len(ps) != ac.EXPECTED_N[t] or len(set(ps)) != len(ps):
            raise SystemExit(f"refusing to score: test set {t} lists {len(ps)} clips ({len(set(ps))} distinct), the "
                             f"plan says {ac.EXPECTED_N[t]}")
    every_test = {p for ps in tp.values() for p in ps}
    test_sources = {ac.source_of(p) if p.startswith(ac.AUG_DIR + "/") else p for p in every_test}
    for arm in ac.ARMS:
        exp = ac.expected_train(arm)
        srcs = {ac.source_of(p) if p.startswith(ac.AUG_DIR + "/") else p for p in exp}
        leaked = sorted((set(exp) & every_test) | (srcs & test_sources))
        if leaked:
            raise SystemExit(f"refusing to score: {arm} trains on test clips (or copies of them): {leaked[:3]}")
        other = [p for p in exp if not p.startswith(ALLOWED_TRAIN)]
        if other:
            raise SystemExit(f"refusing to score: {arm} trains on clips outside the dictionary and its copies: {other[:3]}")
        for kind in ac.SHIFT_KINDS:
            mine = [p for p in exp if p.startswith(f"{ac.AUG_DIR}/{kind}/")]
            want = 100 * sum(b[0] == kind for b in ac.COPIES.get(arm, []))
            if len(mine) != want:
                raise SystemExit(f"refusing to score: {arm} has {len(mine)} aug_arm/{kind} copies, the plan {want}")
    for arm in ac.COPIES:                        # every extra list = its blocks of st_dup_takes.csv's clips, row by row
        rows = [{**{k: r[k] for k in ac.FIELDS}, "npz_path": rc.rel_npz(r["npz_path"])} for r in ac.read_rows(ac.ARMS[arm][2])]
        if rows != ac.block_rows(arm):
            raise SystemExit(f"refusing to score: {ac.ARMS[arm][2]} is not {len(ac.COPIES[arm])} block(s) of dup's "
                             f"clips (same words, frames and sources, only the copy path differs)")
    if not (len(ac.expected_train("dup3")) == len(ac.expected_train("arm_sym3"))
            and len(ac.expected_train("dup")) == len(ac.expected_train("arm_sym")) == len(ac.expected_train("arm_pak"))):
        raise SystemExit("refusing to score: clip counts differ inside a dose pair")
    for t, base in ac.TWINS.items():
        A, B = ac.test_rows(t), ac.test_rows(base)
        for a, b in zip(A, B):
            src = ac.source_of(a["npz_path"]) if t in ac.ELB else a["npz_path"]
            if a["word_id"] != b["word_id"] or src != b["npz_path"]:
                raise SystemExit(f"refusing to score: {t} row {a['npz_path']} is not {base}'s clip {b['npz_path']}")
            if t in ac.ELB and (str(a["start_frame"]), str(a["end_frame"])) != (str(b.get("start_frame") or ""),
                                                                                str(b.get("end_frame") or "")):
                raise SystemExit(f"refusing to score: {t} row {a['npz_path']} has other frames than {base}'s")
    for t in ac.ELB:
        if not all(p.startswith(f"{ac.AUG_DIR}/elb/") for p in tp[t]):
            raise SystemExit(f"refusing to score: {t} has clips outside aug_arm/elb/")
    offs = {r["npz_path"] for r in ac.read_rows(ac.OFFSETS_CSV)}
    if offs != set(ac.data_files_used()):
        raise SystemExit(f"refusing to score: {ac.OFFSETS_CSV} does not list exactly the aug_arm files in use")


def manifest_problems(manifest: Path = ac.DATA_MANIFEST, lm_root: Path = ac.LANDMARKS) -> list[str]:
    """review M4: the frozen arm_data_manifest.csv lists exactly the aug_arm files in use as "data" rows, and each
    row's sha256 is the RAW SHA-256 of the local file (so the files the run verified are the files the plan froze)."""
    if not Path(manifest).is_file():
        return [f"{manifest} not found"]
    with open(manifest, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("role") == "data"]
    probs = []
    if sorted(r["rel_path"] for r in rows) != sorted(ac.data_files_used()):
        probs.append("the data manifest's data rows are not exactly the aug_arm files in use")
    for r in rows:
        f = Path(lm_root) / r["rel_path"]
        if not f.is_file() or rc.file_sha256(f) != r["sha256"]:
            probs.append(f"{r['rel_path']}: raw SHA-256 differs from the data manifest's")
    return probs


def grid_problems() -> list[str]:
    """The arm grid must equal the person205 grid apart from name, out_dir, conditions and the extra test sets; ctrl /
    dup unchanged; every condition on J (plan §5)."""
    import yaml

    g = yaml.safe_load(ac.GRID_YAML.read_text(encoding="utf-8"))
    r = yaml.safe_load(ac.REP_GRID_YAML.read_text(encoding="utf-8"))
    bad = [k for k in set(g) | set(r) if k not in ("name", "conditions", "eval", "paths") and g.get(k) != r.get(k)]
    if {k: v for k, v in g["paths"].items() if k != "out_dir"} != {k: v for k, v in r["paths"].items() if k != "out_dir"}:
        bad.append("paths")
    if {k: v for k, v in g["eval"].items() if k != "extra_test_sets"} != \
            {k: v for k, v in r["eval"].items() if k != "extra_test_sets"}:
        bad.append("eval")
    for a in ac.REPRO_ARMS:
        if g["conditions"].get(a) != r["conditions"].get(a):
            bad.append(f"conditions.{a}")
    if list(g["conditions"]) != list(ac.ARMS) or {c["ckpt"] for c in g["conditions"].values()} != {"joint_stgcn/joint_stgcn.ckpt"}:
        bad.append("conditions (names or checkpoint)")
    xs = {x["name"]: x for x in g["eval"]["extra_test_sets"]}
    if sorted(xs) != sorted(ac.TESTS[1:]):
        bad.append("extra_test_sets")
    for n, x in xs.items():
        if n in ac.TEST_SETS and (x["pairs_csv"], x.get("subsets_json"), x["source"], x["signer_id"]) != ac.TEST_SETS[n][:4]:
            bad.append(f"extra_test_sets.{n}")
    return bad


def list_hashes(arm: str, lm_root: Path = ac.LANDMARKS, kaggle_manifest: Path = ac.KAGGLE_LM_MANIFEST) -> set[str]:
    """The extra_train_hash values the frozen list of `arm` can give (rep_stats.list_hashes): CSV LF or CRLF; npz sizes
    local or, for the dictionary files, the Kaggle (face-stripped) copy's. aug_arm files reach Kaggle unchanged."""
    _, name, rel = ac.ARMS[arm]
    raw = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
    paths = ac.list_paths(arm)
    local = {p: (Path(lm_root) / p).stat().st_size for p in paths if (Path(lm_root) / p).is_file()}
    missing = [p for p in paths if p not in local]
    if missing:
        raise SystemExit(f"refusing to score: {len(missing)} npz of {rel} missing under {lm_root} (first {missing[0]})")
    kag = rs._sizes_from_manifest(kaggle_manifest)
    return {rs.pairs_csv_hash(name, body, [(Path(p).name, sizes[p]) for p in paths])
            for body in (raw, raw.replace(b"\n", b"\r\n")) for sizes in (local, {p: kag.get(p, local[p]) for p in paths})}


def test_hash_candidates(lm_root: Path = ac.LANDMARKS, kaggle_manifest: Path = ac.KAGGLE_LM_MANIFEST) -> dict:
    """{extra test set: the hashes rumooz_ml.extra_tests.load_test_set gives its frozen list} (rep_stats rule)."""
    out = {}
    tp = ac.test_paths()
    for t in ac.TESTS[1:]:
        cands = set()
        for crlf in (False, True):
            for size in rs._size_fns(lm_root, kaggle_manifest):
                h = hashlib.sha1(rs._body(ac.TEST_SETS[t][0], crlf))
                for q in tp[t]:
                    h.update(f"{Path(q).name}:{size(q)};".encode())
                cands.add(h.hexdigest()[:12])
        out[t] = cands
    return out


def check_run(rec: dict, arm: str, seed: int, ckpt: str, hashes: dict, ts_hashes: dict, dh_cands: set[str]) -> None:
    st = ac.stem(arm, seed)
    if (rec.get("condition"), str(rec.get("shots")), rec.get("seed")) != (arm, str(ac.shots(arm)), seed):
        raise SystemExit(f"refusing to score: {st}.json is run {rec.get('condition')} {rec.get('shots')} {rec.get('seed')}")
    if (rec.get("spec") or {}).get("ckpt") != ckpt:
        raise SystemExit(f"refusing to score: {st} used checkpoint {(rec.get('spec') or {}).get('ckpt')}, grid {ckpt}")
    exp = ac.expected_train(arm)
    names, want = Counter(c.split("#")[0] for c in rec.get("train_clips", [])), Counter(Path(p).name for p in exp)
    if names != want:
        raise SystemExit(f"refusing to score: {st} trained on clips other than its frozen lists (extra: "
                         f"{sorted(names - want)[:3]}, missing: {sorted(want - names)[:3]})")
    if rec.get("n_train") != len(exp):
        raise SystemExit(f"refusing to score: {st} n_train {rec.get('n_train')}, expected {len(exp)}")
    if ac.ARMS[arm][1]:
        got = (rec.get("extra_train_name"), rec.get("n_train_main"), rec.get("n_extra_train"))
        want_c = (ac.ARMS[arm][1], len(ac.dictionary_takes()), len(ac.list_paths(arm)))
        if got != want_c:
            raise SystemExit(f"refusing to score: {st} extra list / counts {got}, expected {want_c}")
        if rec.get("extra_train_hash") not in hashes[arm]:
            raise SystemExit(f"refusing to score: {st} extra_train_hash {rec.get('extra_train_hash')} is not the "
                             f"frozen {ac.ARMS[arm][2]}'s {sorted(hashes[arm])}")
    elif "extra_train_name" in rec:
        raise SystemExit(f"refusing to score: {st} has an extra list {rec['extra_train_name']}")
    xt = rec.get("extra_test_sets") or {}
    for t in ac.TESTS[1:]:
        if (xt.get(t) or {}).get("n_clips") != ac.EXPECTED_N[t]:
            raise SystemExit(f"refusing to score: {st} loaded {(xt.get(t) or {}).get('n_clips')} {t} clips, the plan "
                             f"says {ac.EXPECTED_N[t]}")
        if (xt.get(t) or {}).get("hash") not in ts_hashes[t]:
            raise SystemExit(f"refusing to score: {st} recorded {t} test-set hash {(xt.get(t) or {}).get('hash')}, not "
                             f"the frozen {ac.TEST_SETS[t][0]}'s {sorted(ts_hashes[t])}")
    if rec.get("data_hash") not in dh_cands:
        raise SystemExit(f"refusing to score: {st} data_hash {rec.get('data_hash')} is not the frozen data's "
                         f"{sorted(dh_cands)}")


def expected_files() -> list[str]:
    return [f"{ac.stem(a, s)}{x}" for a in ac.ARMS for s in ac.SEEDS
            for x in (".json", *[f"{ac.SUFFIX[t]}__{k}" for t in ac.TESTS for k in ("pred.csv", "logits.npy")])]


def unexpected_files(grid: Path) -> list[str]:
    want = set(expected_files())
    return sorted(p.name for p in Path(grid).iterdir() if p.is_file() and RUN_FILE.search(p.name)
                  and p.name not in want and not p.name.endswith("__model.pt"))


def load_grid(grid: Path, ckpt: str, hashes: dict, ts_hashes: dict, dh_cands: set[str]) -> tuple[dict, list[str], list]:
    """-> ({arm: {test: stacked metrics}}, class order, code commits recorded). Checks every run and file."""
    missing = [f for f in expected_files() if not (grid / f).is_file()]
    if missing:
        raise SystemExit(f"refusing to score: {len(missing)} expected files missing in {grid}: {missing[:5]}")
    frozen = {t: {Path(r["npz_path"]).name: r for r in ac.test_rows(t)} for t in ac.TESTS}
    R, classes, first, seen, commits = {}, None, None, {}, set()
    for arm in ac.ARMS:
        per = {t: [] for t in ac.TESTS}
        for s in ac.SEEDS:
            st = ac.stem(arm, s)
            rec = json.loads((grid / f"{st}.json").read_text(encoding="utf-8"))
            check_run(rec, arm, s, ckpt, hashes, ts_hashes, dh_cands)
            commits.add(rec.get("git_commit"))
            first = first or (st, rs.settings(rec))
            if rs.settings(rec) != first[1]:
                diff = [k for k, v in rs.settings(rec).items() if v != first[1][k]]
                raise SystemExit(f"refusing to score: {st} differs from {first[0]} in {diff}")
            classes = classes or rec["class_order"]
            if rec["class_order"] != classes or len(classes) != 100:
                raise SystemExit(f"refusing to score: {st} has another class order")
            for t in ac.TESTS:
                lf = grid / f"{st}{ac.SUFFIX[t]}__logits.npy"
                m = rs.clip_metrics(grid / f"{st}{ac.SUFFIX[t]}__pred.csv", lf, classes)
                if set(m) != set(frozen[t]) or len(m) != ac.EXPECTED_N[t]:
                    raise SystemExit(f"refusing to score: {st} scored {len(m)} {t} clips, not the frozen "
                                     f"{ac.EXPECTED_N[t]}")
                for n, x in m.items():
                    fr = frozen[t][n]
                    if x["word"] != fr["word_id"]:
                        raise SystemExit(f"refusing to score: {st} {t} clip {n} has word {x['word']}, the frozen list "
                                         f"{fr['word_id']}")
                    if x["start"] is not None and (str(x["start"]).strip(), str(x["end"]).strip()) != \
                            (str(fr.get("start_frame") or "").strip(), str(fr.get("end_frame") or "").strip()):
                        raise SystemExit(f"refusing to score: {st} {t} clip {n} is frames {x['start']}-{x['end']}, the "
                                         f"frozen list {fr.get('start_frame')}-{fr.get('end_frame')}")
                bad = rs.json_metric_problems(rec, t, m)
                if bad:
                    raise SystemExit(f"refusing to score: {st} {t}: its logits file does not give what the run "
                                     f"recorded ({bad[0]}); files of another test set or run?")
                h = hashlib.sha256(lf.read_bytes()).hexdigest()
                if (t, h) in seen:
                    raise SystemExit(f"refusing to score: {st} and {seen[(t, h)]} have byte-identical {t} logits "
                                     f"(a copied run)")
                seen[(t, h)] = st
                per[t].append(m)
        R[arm] = {t: rs.stack(v) for t, v in per.items()}
    return R, classes, sorted(str(c) for c in commits)


def reproduction(grid: Path, ref_grid: Path, frozen: dict[str, str] | None) -> tuple[str, list[str], dict]:
    """plan §7: ctrl and dup seeds 0-5 vs the person205 grid's (rep_stats.reproduction, other arms and test sets).
    -> ("exact" | "approximate" | "fail", lines, stats)."""
    L, eq_all, hard, dh_diff, max_diff, top5_same, top5_n = [], True, [], [], 0.0, 0, 0
    commits = set()
    for arm in ac.REPRO_ARMS:
        for s in ac.SEEDS:
            st = ac.stem(arm, s)
            a, b = grid / st, Path(ref_grid) / st
            need = [Path(f"{b}{x}") for x in (".json", *[f"{ac.SUFFIX[t]}__{k}" for t in ac.REF_TESTS
                                                         for k in ("pred.csv", "logits.npy")])]
            if any(not p.is_file() for p in need):
                hard.append(f"{st}: reference file {next(p for p in need if not p.is_file())} not found")
                continue
            ja, jb = (json.loads(Path(f"{x}.json").read_text(encoding="utf-8")) for x in (a, b))
            commits.add(ja.get("git_commit"))
            same = {"train clips": ja["train_clips"] == jb["train_clips"], "class order": ja["class_order"] == jb["class_order"],
                    **{k: ja.get(k) == jb.get(k) for k in ("train_cfg", "loader_cfg", "select_kw")}}
            bad = [k for k, v in same.items() if not v]
            if bad:
                hard.append(f"{st}: {bad} differ from the reference run")
            if ja.get("data_hash") != jb.get("data_hash"):
                dh_diff.append(f"{st}: data hash {ja.get('data_hash')} vs the reference's {jb.get('data_hash')}")
            diffs, eq = [], True
            for t in ac.REF_TESTS:
                la = np.load(f"{a}{ac.SUFFIX[t]}__logits.npy", allow_pickle=False)
                lb = np.load(f"{b}{ac.SUFFIX[t]}__logits.npy", allow_pickle=False)
                na, nb = ([r["npz"] for r in csv.DictReader(open(f"{x}{ac.SUFFIX[t]}__pred.csv", encoding="utf-8"))]
                          for x in (a, b))
                if la.shape != lb.shape or na != nb:
                    hard.append(f"{st}: {t} clips differ from the reference run")
                    eq = False
                    continue
                d = float(np.abs(la.astype(np.float64) - lb.astype(np.float64)).max()) if la.size else 0.0
                max_diff = max(max_diff, d)
                top5_same += int((rs._top5(la) == rs._top5(lb)).all(1).sum())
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
        probs = [p for c in sorted(commits) for p in ac.commit_problems(c, frozen)]
        if probs:
            return "fail", L + [f"- STOP: {p}" for p in probs], stats
    return "approximate", L, stats


# ---------------------------------------------------------------------------------------------- analysis

def q0_lines(q: dict) -> list[str]:
    cb, ca, d, h = q["cost_base"], q["cost_arm"], q["D"], q["H"]
    L = [f"| test set | C({q['base']}) | C({q['arm']}) | D = C({q['base']}) - C({q['arm']}) | SE_t(D) |",
         "|---|---|---|---|---|"]
    for t in ac.Q0_SETS:
        L.append(f"| {t} | {cb['t'][t]['d']:+.4f} | {ca['t'][t]['d']:+.4f} | {d['t'][t]['d']:+.4f} | {d['t'][t]['se']:.4f} |")
    L.append(f"| **summary** | {cb['d']:+.4f} (SE {cb['se']:.4f}) | {ca['d']:+.4f} (SE {ca['se']:.4f}) | "
             f"**{d['d']:+.4f}** (SE {d['se']:.4f}) | |")
    L += ["", f"- REDUCED needs C({q['base']}) > 1.645 SE ({cb['d']:+.4f} vs {ac.Z * cb['se']:.4f}) and D > 1.645 SE = "
              f"{ac.Z * d['se']:.4f} (seed term max(var {d['seed_var']:.6f}, floor {ac.Q0_FLOOR}) / 6); reliably "
              f"detected: {ac.POWER_K * d['se']:.4f}; \"partly reduced\" if C({q['arm']}) > 1.645 SE "
              f"({ca['d']:+.4f} vs {ac.Z * ca['se']:.4f})",
          f"- NOT REDUCED needs C({q['base']}) > 1.645 SE ({cb['d']:+.4f} vs {ac.Z * cb['se']:.4f}) and "
          f"C({q['arm']}) - 0.5 C({q['base']}) = {h['d']:+.4f} > 1.645 SE = {ac.Z * h['se']:.4f}",
          f"- share of the cost removed, D / C({q['base']}): "
          + (f"{d['d'] / cb['d']:.2f}" if abs(cb["d"]) > 1e-12 else "-")]
    return L


def run(grid: Path, out: Path, ref_grid: Path = ac.REF_GRID, console: Path | None = None, check_freeze: bool = True,
        lm_root: Path = ac.LANDMARKS, kaggle_manifest: Path = ac.KAGGLE_LM_MANIFEST,
        test_lm_root: Path = ac.LANDMARKS, test_kaggle_manifest: Path = ac.KAGGLE_LM_MANIFEST) -> dict:
    """check_freeze=False is for the tests on SYNTHETIC grids only (no Addendum 1, no local or commit guards)."""
    frozen = None
    if check_freeze:
        frozen = ac.check_frozen(console=console)["files"]
        probs = ac.local_guards(out, {"files": frozen})
        if probs:
            raise SystemExit("refusing to score: " + "; ".join(probs))
    gp = grid_problems()
    if gp:
        raise SystemExit(f"refusing to score: the arm grid differs from the person205 grid in {gp}")
    grid = Path(grid)
    ckpt = "joint_stgcn/joint_stgcn.ckpt"
    check_lists()
    if check_freeze:
        bad = manifest_problems()
        if bad:
            raise SystemExit("refusing to score: " + "; ".join(bad[:5]))
    hashes = {a: list_hashes(a, lm_root, kaggle_manifest) for a in ac.ARMS if ac.ARMS[a][1]}
    R, classes, commits = load_grid(grid, ckpt, hashes, test_hash_candidates(test_lm_root, test_kaggle_manifest),
                                    rs.data_hash_candidates(test_lm_root, test_kaggle_manifest))
    if frozen is not None:
        bad = [p for c in commits for p in ac.commit_problems(c, frozen)]
        if bad:
            raise SystemExit("refusing to score: " + "; ".join(bad))
    for a in ac.ARMS:
        for t, b in ac.TWINS.items():
            if R[a][t]["names"] != R[a][b]["names"] or R[a][t]["words"] != R[a][b]["words"]:
                raise SystemExit(f"refusing to score: {t} and {b} are not the same clips")
    out.mkdir(parents=True, exist_ok=True)
    extra = unexpected_files(grid)
    L = ["# Arm-position augmentation: results (docs/ml/ARM_AUG_PLAN.md)", "",
         f"Grid: `{grid}`; checkpoint J. Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign (both "
         f"versions): mean over its 5 people of their cell-weighted means. Code commit(s) of the runs: {commits}.", "",
         "Leak guard: no training clip (copy or not) is a test clip; every training copy comes from a dictionary "
         "training take, every elbow test copy from its test clip; dup / arm_sym / arm_pak add the same clips; every run "
         "trained on exactly its frozen list and scored exactly the frozen clips of every test set.",
         f"Unexpected run files in the grid folder (not read by any rule): {extra or 'none'}.", ""]
    status, rl, rstat = reproduction(grid, ref_grid, frozen)
    L += [f"## Reproduction gates (ctrl, dup seeds 0-5 vs `{ref_grid}`): **reproduction {status}**", ""] + rl
    if status == "approximate":
        L += ["", f"Logits are not bit-identical; training clips, settings, data hash and code commit are as frozen, so "
                  f"the analysis goes on with this grid's own contrasts (plan §7). Largest logit difference "
                  f"{rstat['max_abs_diff']:.3g}; clips with an identical top-5: {rstat['top5_identical_share']:.1%}."]
    if status == "fail":
        (out / "ARM.md").write_text("\n".join(L + ["", "**STOPPED: a reproduction gate failed (plan §9).**"]) + "\n",
                                    encoding="utf-8")
        raise SystemExit(f"a reproduction gate failed: see {out / 'ARM.md'}")
    I = Index(R, classes)
    res = {"reproduction": status, "reproduction_stats": rstat, "code_commits": commits,
           "ties": rs.ties(R), "unexpected_files": extra}

    cols = []
    for t in ac.TESTS:
        cols += [(t, "rr"), (t, "top1"), (t, "top5")] + ([(t, "t11")] if t in ac.PAK_SETS else [])
    lv = {a: {c: level(I, R, a, c[0], c[1]) for c in cols} for a in ac.ARMS}
    head = [f"{t} {m}" for t, m in cols]
    L += ["", "## Levels (optimistic: HFAD / Hassan reused many times; PakSign: seventh scored use)", "",
          "| arm | " + " | ".join(head) + " |", "|---|" + "---|" * len(cols)]
    L += [f"| {a} | " + " | ".join(fmt(lv[a][c]) for c in cols) + " |" for a in ac.ARMS]
    with open(out / "arm_levels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", *[h.replace(" ", "_") for h in head]])
        for a in ac.ARMS:
            w.writerow([a, *["" if lv[a][c] != lv[a][c] else round(lv[a][c], 6) for c in cols]])
    L += ["", f"Rows where another word has exactly the true word's logit (a tie counts for the model): "
              f"{res['ties']['ties']} of {res['ties']['rows']}"]

    # Q0: decided on the HIGH dose; the low dose is a second dose point (secondary, no verdict)
    hi_a, hi_b = ac.HIGH
    lo_a, lo_b = ac.LOW
    q = q0(R, I, hi_a, hi_b)
    q_low = q0(R, I, lo_a, lo_b)
    L += ["", f"## Q0 (mechanism, primary, HIGH dose): does {hi_a} reduce the cost of the elbow step on the clean "
              f"sets, against {hi_b}?", "",
          "C = RR(set) - RR(set_elb), paired by clip (the same clips with PakSign's elbow position imitated).", ""]
    L += q0_lines(q) + ["", f"**Q0: {q0_text(q)}**"]
    L += ["", f"### Q0 at the low dose (secondary: {lo_a} against {lo_b}; a second dose point, never a verdict on its "
              f"own)", ""] + q0_lines(q_low)[:-3] + [
          f"- D(low) = {q_low['D']['d']:+.4f} (SE {q_low['D']['se']:.4f}); description by the same logic, not a "
          f"verdict: {q0_text(q_low)}"]
    dose = ("dose-response consistent" if q["D"]["d"] > q_low["D"]["d"] else "dose-response not consistent")
    L += ["", f"**Dose reading (descriptive, no test attached): {dose}** (D high {q['D']['d']:+.4f} vs D low "
              f"{q_low['D']['d']:+.4f}; \"consistent\" = the high-dose D is larger)"]
    q_pak = q0(R, I, "arm_pak", "dup")
    q_ctrl = rs.difference(I, [(t, t, elbow_cost(R, "ctrl", t), t, np.zeros_like(elbow_cost(R, "ctrl", t)), None)
                               for t in ac.Q0_SETS], floor=None)
    L += ["", "### Q0 alongside (descriptive): arm_pak against dup; C(ctrl)", ""] + q0_lines(q_pak)[:-3]
    L += ["", f"- C(ctrl) summary {q_ctrl['d']:+.4f} (SE {q_ctrl['se']:.4f}); the phone-gap diagnostic measured "
              f"+0.0201 (SE 0.0076) for the same step and the same six ctrl models (local, half-precision weights)",
          "- arm_pak is trained toward the very position the elbow sets imitate, so its Q0 is close to true by "
          "construction; it is shown, not judged."]
    res.update(q0=q["verdict"], q0_label=q["label"], q0_reason=q["reason"], q0_detail=q, q0_low=q_low,
               q0_low_description=q0_text(q_low), dose_reading=dose, q0_arm_pak=q_pak, q0_cost_ctrl=q_ctrl)

    # Q1 (high dose, primary), the low dose (secondary quantities only), Q2 (supporting)
    for key, title in (("q1", "primary, the product question, HIGH dose"),
                       ("q1_low", "secondary, LOW dose: quantities only, no verdict"),
                       ("q2", "supporting; tuned to the test set POINTS")):
        a, b = ac.CONTRASTS[key]
        c = contrast(R, I, a, b, [ac.Q1_SET], floor=ac.Q1_FLOOR)       # review M2: seed floor 0.00077
        harm = contrast(R, I, a, b, ac.HARM_SETS)
        hf = contrast(R, I, a, b, ["hfad"])["t"]["hfad"]
        top1 = contrast(R, I, a, b, [ac.Q1_SET], metric="top1")["t"][ac.Q1_SET]
        L += ["", f"## {key.upper()} ({title}): d = {a} - {b} on paksign (RR)", ""] + rs.lines(c)
        L += ["", f"- clean sets {list(ac.HARM_SETS)} (no harm allowed): summary {harm['d']:+.4f} (SE {harm['se']:.4f}; "
                  f"harm if below {-ac.Z * harm['se']:+.4f}); per set " + ", ".join(
                      f"{t} {x['d']:+.4f} (SE {x['se']:.4f})" for t, x in harm["t"].items()),
              f"- hfad (reported, never counted): {hf['d']:+.4f} (SE {hf['se']:.4f})",
              f"- paksign top-1: {top1['d']:+.4f} (SE {top1['se']:.4f})"]
        if key == "q1_low":
            v = None
        else:
            v = product_verdict(c, harm)
            note = ""
            if v == "UNCLEAR" and c["d"] > ac.Z * c["se"]:
                note = " (a PakSign gain together with harm on the clean sets)"
            elif v == "UNCLEAR":
                note = " (UNCLEAR is not \"no effect\"; plan §6 states it as the likely outcome)"
            L += ["", f"**{key.upper()}: {v}**{note}"]
        res[key], res[f"{key}_contrast"], res[f"{key}_harm"], res[f"{key}_hfad"], res[f"{key}_top1"] = v, c, harm, hf, top1

    # Q3
    L += ["", "## Q3 (supporting, test-time): paksign_cut - paksign, the same clips cut with rule R1 (RR)", "",
          "| arm | d | SE | 1.645 SE | reading |", "|---|---|---|---|---|"]
    q3 = {}
    for a in ac.ARMS:
        c = rs.difference(I, [("paksign", "paksign_cut", R[a]["paksign_cut"]["rr"], "paksign", R[a]["paksign"]["rr"], None)],
                          floor=None)
        reading = ("cutting helps" if c["d"] > ac.Z * c["se"] else "cutting costs" if c["d"] < -ac.Z * c["se"]
                   else "no clear effect")
        q3[a] = {"contrast": c, "reading": reading}
        L.append(f"| {a}{'' if a in ac.Q3_ARMS else ' (shown)'} | {c['d']:+.4f} | {c['se']:.4f} | {ac.Z * c['se']:.4f} | "
                 f"{reading} |")
    L += ["", "- Under ctrl this re-measures the diagnostic's +0.0312 (SE 0.0272) with the same six models at full "
              f"precision; it is not a new test of the cut. Under {ac.Q3_ARMS[1]} the models are new; the clips are "
              f"the same."]
    res["q3"] = {a: {"d": v["contrast"]["d"], "se": v["contrast"]["se"], "reading": v["reading"]} for a, v in q3.items()}

    tot = contrast(R, I, hi_a, "ctrl", [ac.Q1_SET], floor=ac.Q1_FLOOR)
    beats_ctrl = tot["d"] > 0                # review M1: the product today is ctrl
    joins = res["q1"] == "HELPED" and beats_ctrl
    L += ["", "## Role rule (plan §6)", "",
          f"- {hi_a} - ctrl on paksign (point estimate): {tot['d']:+.4f} -> " + ("above 0" if beats_ctrl else
                                                                                  "NOT above 0"),
          f"- Q1 (high dose) = {res['q1']}; Q0 (high dose) = {res['q0']}; {dose}; Q2 = {res['q2']} (Q2 and the low "
          f"dose cannot change the recipe on their own)",
          f"- **{'the arm-position augmentation (' + hi_a + ') joins the product recipe' if joins else 'the arm-position augmentation does NOT join the product recipe'}**"]
    res["role"] = "joins" if joins else "does not join"
    res["high_beats_ctrl"] = beats_ctrl

    L += ["", "## Also reported (descriptive, not decisive)", "", f"### {hi_a} - ctrl on paksign (the practical total)",
          ""] + rs.lines(tot)
    pairs = [ac.HIGH, ac.LOW, ("arm_pak", "dup")]
    L += ["", "### Per PakSign person (RR, aggregate over that person's clips)", "",
          "| person | " + " | ".join(f"{a} - {b}" for a, b in pairs) + " |", "|---|" + "---|" * len(pairs)]
    per = {}
    for p in PAK_SIGNERS:
        k = I.keep("paksign", person=p)
        per[p] = {f"{a}-{b}": float(I.agg("paksign", R[a]["paksign"]["rr"].mean(0) - R[b]["paksign"]["rr"].mean(0), k)[0])
                  for a, b in pairs}
        L.append(f"| {p} | " + " | ".join(f"{per[p][f'{a}-{b}']:+.4f}" for a, b in pairs) + " |")
    res.update(high_minus_ctrl=tot, per_person=per,
               levels={a: {" ".join(c): v for c, v in lv[a].items()} for a in ac.ARMS})
    (out / "arm_results.json").write_text(json.dumps(res, indent=1, default=lambda o: None), encoding="utf-8")
    (out / "ARM.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", help="the kernel output's results/arm_grid folder")
    ap.add_argument("--ref-grid", default=str(ac.REF_GRID), help="the person205 run's rep_grid folder")
    ap.add_argument("--console", help="fine-tuning console log (checkpoint line)")
    ap.add_argument("--out", default=str(ac.OUT))
    ap.add_argument("--freeze-lines", action="store_true", help="print the Addendum 1 lines (plan §7) and exit")
    a = ap.parse_args(argv)
    if a.freeze_lines:
        print("\n".join(ac.freeze_lines()))
        return
    if not a.grid:
        ap.error("--grid is required")
    run(Path(a.grid), Path(a.out), Path(a.ref_grid), Path(a.console) if a.console else None)


if __name__ == "__main__":
    main()
