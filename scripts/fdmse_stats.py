r"""FDMSE plan scoring (docs/ml/FDMSE_PRETRAIN_PLAN.md §5-7): Q1 decision (does FDMSE in pretraining help?), Q2 seed
noise, Q3 attribution contrasts, and the product rule, from the fine-tuning grid's per-run prediction files.

    .venv\Scripts\python -I scripts\fdmse_stats.py --grid <kernel output>\results\fdmse_grid [--out results\analysis_fdmse]

Refuses to run unless (1) every file listed in the plan's Addenda 1 and 2 matches its frozen SHA-256, (2) the plan text
above Addendum 1 equals the frozen commit's, (3) the fine-tuning console log shows each pretrained checkpoint with
the SHA-256 prefix frozen in Addendum 2, (4) no run trained on a clip it is scored on, and (5) the re-run J condition
reproduces the saved J (PakSign top-1 20.4%, HFAD 2-shot top-1 44.3%).

Per clip, every metric is averaged over the fine-tuning seeds 0-2 (and over the two seeds of a recipe for J-bar /
J2-bar). PakSign values are cell-weighted (signer x word cells); intervals come from a two-way bootstrap (signers x
words, 10,000 replicates, seed 0) of the PAIRED difference matrix. HFAD / Hassan: one cell per word, bootstrap over
words. Run noise (plan §6): sigma^2 = [(J - J-s1)^2 + (J2 - J2-s1)^2] / 4 on the pooled metric.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "ml" / "FDMSE_PRETRAIN_PLAN.md"
ARMS = {"J": "j_C", "J-s1": "j_s1_C", "J2": "j2_C", "J2-s1": "j2_s1_C", "A120": "a120_C", "asl": "asl_C",
        "J-noaug": "jnoaug_C"}
CKPT_OF = {"j_C": "joint_stgcn", "j_s1_C": "j_s1_stgcn", "j2_C": "j2_stgcn", "j2_s1_C": "j2_s1_stgcn",
           "a120_C": "a120_stgcn", "asl_C": "asl_stgcn", "jnoaug_C": "joint_noaug_stgcn"}
SEEDS = (0, 1, 2)
Z = 1.645
N_BOOT = 10000
SUFFIX = {"paksign": "__paksign", "hfad": "", "hassan": "__hassan"}
REPRO = {"paksign_top1": 20.4, "hfad_top1": 44.3}   # saved J, 2 shots (FINDINGS_PAKSIGN.md, FINDINGS_J.md)
Q3 = [("J-bar - A120", ("J", "J-s1"), ("A120",), 1.5, "INCLUDE data at J's recipe (+ 2nd head, 13% more items)"),
      ("A120 - asl", ("A120",), ("asl",), 2.0, "augmentation + weight decay + full 120-epoch schedule"),
      ("J - J-noaug", ("J",), ("J-noaug",), 2.0, "augmentation + weight decay, with INCLUDE")]


# ---------------------------------------------------------------------------------------------- freeze

def text_sha256(path: Path) -> str:
    """SHA-256 with CRLF -> LF (git on Windows may rewrite line endings on checkout), as paksign_eval.text_sha256."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def addenda(text: str) -> tuple[dict, dict, str | None]:
    """-> ({path: sha256} from Addenda 1-2, {checkpoint name: sha256} from Addendum 2, frozen commit or None)."""
    files, ckpts = {}, {}
    for head in ("## Addendum 1", "## Addendum 2"):
        if head in text:
            sec = text.split(head, 1)[1].split("\n## ", 1)[0]
            files.update(re.findall(r"^- `([^`]+)` sha256 `([0-9a-f]{64})`", sec, re.M))
            ckpts.update(re.findall(r"^- ckpt `([^`]+)` sha256 `([0-9a-f]{64})`", sec, re.M))
    m = re.search(r"^- plan text frozen at commit `([0-9a-f]{7,40})`", text, re.M)
    return files, ckpts, (m.group(1) if m else None)


def check_frozen(console: Path | None) -> None:
    text = PLAN.read_text(encoding="utf-8")
    if "## Addendum 2" not in text:
        raise SystemExit("refusing to score: the plan has no Addendum 2 (checkpoints + scorer) yet")
    files, ckpts, commit = addenda(text)
    bad = [p for p, h in files.items() if text_sha256(ROOT / p) != h]
    if bad or "scripts/fdmse_stats.py" not in files:
        raise SystemExit(f"refusing to score: frozen files changed or the scorer is not frozen: {bad}")
    if commit is None:
        raise SystemExit("refusing to score: Addendum 2 names no frozen plan commit")
    old = subprocess.run(["git", "show", f"{commit}:docs/ml/FDMSE_PRETRAIN_PLAN.md"], cwd=ROOT, capture_output=True)
    body = lambda t: t.replace("\r\n", "\n").split("\n## Addendum 1", 1)[0]  # noqa: E731
    if old.returncode or body(old.stdout.decode("utf-8")) != body(text):
        raise SystemExit(f"refusing to score: the plan text above Addendum 1 differs from commit {commit}")
    if set(ckpts) != set(CKPT_OF.values()):
        raise SystemExit(f"refusing to score: Addendum 2 lists checkpoints {sorted(ckpts)}")
    if console is None or not console.exists():
        raise SystemExit("refusing to score: the fine-tuning console log is needed to check the checkpoints")
    log = console.read_text(encoding="utf-8", errors="replace")
    for name, h in ckpts.items():
        seen = re.findall(rf"checkpoint {re.escape(name)}: .*?\(sha256 ([0-9a-f]{{16}})\.\.\.\)", log)
        if not seen or any(s != h[:16] for s in seen):
            raise SystemExit(f"refusing to score: checkpoint {name} loaded with sha256 {seen}, frozen {h[:16]}")
    print(f"freeze check ok ({len(files)} files, {len(ckpts)} checkpoints, plan commit {commit})")


# ---------------------------------------------------------------------------------------------- data

def rows(name: str) -> list[dict]:
    with open(ROOT / "configs" / name, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if (r.get("word_id") or "").strip()]


PAK = {Path(r["npz_path"]).name: r for r in rows("paksign_test.csv")}
PAK_WORDS = sorted({r["word_id"] for r in PAK.values()})
PAK_SIGNERS = sorted({r["signer"] for r in PAK.values()})
SUBSETS = {"hfad": json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8")),
           "hassan": json.loads((ROOT / "configs/hassan_test_subsets.json").read_text(encoding="utf-8"))}


def clip_metrics(pred_csv: Path, logits_npy: Path, classes: list[str]) -> dict:
    """npz name -> {"word", "top1", "top5", "mrr", "t11"} (rows of pred_csv; logits in the same order).
    mrr = 1 / rank of the true word among all classes; t11 = top-1 among the 11 PakSign words."""
    lg = np.load(logits_npy, allow_pickle=False)
    with open(pred_csv, encoding="utf-8") as f:
        rs = list(csv.DictReader(f))
    assert len(rs) == len(lg), (pred_csv, len(rs), len(lg))
    cid = {c: i for i, c in enumerate(classes)}
    w11 = np.array([cid[w] for w in PAK_WORDS if w in cid])
    out = {}
    for r, z in zip(rs, lg):
        y = cid[r["word_id"]]
        rank = int((z > z[y]).sum()) + 1
        out[r["npz"]] = {"word": r["word_id"], "top1": float(rank == 1), "top5": float(rank <= 5), "mrr": 1.0 / rank,
                         "t11": float(w11[np.argmax(z[w11])] == y) if r["word_id"] in PAK_WORDS else float("nan")}
    return out


def load_arm(grid: Path, cond: str, test: str) -> dict:
    """Seed-mean per-clip metrics of one condition on one test set; asserts no clip was trained on."""
    per_seed = []
    for s in SEEDS:
        stem = f"{cond}__shots-2__seed-{s}"
        rec = json.loads((grid / f"{stem}.json").read_text(encoding="utf-8"))
        train = {c.split("#")[0] for c in rec.get("train_clips", [])}
        assert train, f"{stem}: no train_clips recorded"
        m = clip_metrics(grid / f"{stem}{SUFFIX[test]}__pred.csv", grid / f"{stem}{SUFFIX[test]}__logits.npy",
                         rec["class_order"])
        leaked = [n for n in m if n in train]
        assert not leaked, f"{stem}: scored on {len(leaked)} of its own training clips"
        if test == "hfad":
            assert not [n for n in train if n in PAK], f"{stem}: trained on PakSign"
        per_seed.append(m)
    keys = per_seed[0].keys()
    assert all(d.keys() == keys for d in per_seed), f"{cond} {test}: seeds scored different clips"
    return {k: {m: (np.mean([d[k][m] for d in per_seed]) if m != "word" else per_seed[0][k][m])
                for m in per_seed[0][k]} for k in keys}


def mean_of(arms: list[dict]) -> dict:
    return {k: {m: (np.mean([a[k][m] for a in arms]) if m != "word" else arms[0][k][m]) for m in arms[0][k]}
            for k in arms[0]}


def diff(a: dict, b: dict) -> dict:
    assert a.keys() == b.keys()
    return {k: {m: (a[k][m] - b[k][m] if m != "word" else a[k][m]) for m in a[k]} for k in a}


def cells(clips: dict, metric: str, test: str, subset: str = "all") -> np.ndarray:
    """PakSign: signer x word cell means; HFAD / Hassan: 1 x word (one cell per word of the subset)."""
    if test == "paksign":
        mat = np.full((len(PAK_SIGNERS), len(PAK_WORDS)), np.nan)
        for si, s in enumerate(PAK_SIGNERS):
            for wi, w in enumerate(PAK_WORDS):
                v = [c[metric] for n, c in clips.items() if PAK[n]["signer"] == s and c["word"] == w]
                if v:
                    mat[si, wi] = np.mean(v)
        return mat
    keep = None if subset == "all" else set(SUBSETS[test][subset])
    words = sorted({c["word"] for c in clips.values() if keep is None or c["word"] in keep})
    return np.array([[np.mean([c[metric] for c in clips.values() if c["word"] == w]) for w in words]])


def boot_sd(mat: np.ndarray, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    S, W = mat.shape
    vals = np.empty(N_BOOT)
    for b in range(N_BOOT):
        si = rng.integers(0, S, S) if S > 1 else np.zeros(1, int)
        vals[b] = np.nanmean(mat[np.ix_(si, rng.integers(0, W, W))])
    return float(np.nanstd(vals))


def pooled(clips: dict, metric: str, test: str, subset: str = "all") -> float:
    return float(np.nanmean(cells(clips, metric, test, subset)))


# ---------------------------------------------------------------------------------------------- analysis

def run(grid: Path, out: Path, console: Path | None, check_freeze: bool = True, check_repro: bool = True) -> dict:
    if check_freeze:
        check_frozen(console)
    out.mkdir(parents=True, exist_ok=True)
    tests = ("paksign", "hfad", "hassan")
    R = {(a, t): load_arm(grid, c, t) for a, c in ARMS.items() for t in tests}
    L = ["# FDMSE plan: results (docs/ml/FDMSE_PRETRAIN_PLAN.md)", "",
         f"Grid: `{grid}`. Metrics are % (MRR x 100); seeds 0-2 averaged per clip; PakSign cell-weighted.", ""]

    rep = {"paksign_top1": 100 * pooled(R["J", "paksign"], "top1", "paksign"),
           "hfad_top1": 100 * float(np.mean([c["top1"] for c in R["J", "hfad"].values()]))}
    L += ["## Reproduction check (re-run J vs saved J)", ""] + [f"- {k}: {v:.1f} (saved J {REPRO[k]})" for k, v in rep.items()]
    if check_repro and any(abs(rep[k] - REPRO[k]) > 0.05 for k in REPRO):
        (out / "FDMSE.md").write_text("\n".join(L + ["", "**STOPPED: the re-run J does not reproduce the saved J.**"]),
                                      encoding="utf-8")
        raise SystemExit(f"re-run J does not reproduce the saved J: {rep}")

    # levels (Q2 table)
    cols = [("paksign", "mrr", "all"), ("paksign", "top1", "all"), ("paksign", "top5", "all"), ("paksign", "t11", "all"),
            ("hfad", "top1", "all"), ("hfad", "top1", "clean"), ("hfad", "mrr", "all"),
            ("hassan", "top1", "all"), ("hassan", "top1", "clean"), ("hassan", "mrr", "all")]
    L += ["", "## Levels", "", "| arm | " + " | ".join(f"{t} {m} {s}" for t, m, s in cols) + " |",
          "|---|" + "---|" * len(cols)]
    level = {}
    for a in ARMS:
        level[a] = {c: 100 * pooled(R[a, c[0]], c[1], c[0], c[2]) for c in cols}
        L.append(f"| {a} | " + " | ".join(f"{level[a][c]:.1f}" for c in cols) + " |")
    with open(out / "levels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", *[f"{t}_{m}_{s}" for t, m, s in cols]])
        for a in ARMS:
            w.writerow([a, *[round(level[a][c], 3) for c in cols]])

    def sigma2(c) -> float:   # plan §6: two seed pairs, each difference has variance 2 sigma^2
        return ((level["J"][c] - level["J-s1"][c]) ** 2 + (level["J2"][c] - level["J2-s1"][c]) ** 2) / 4

    # Q1
    c0 = ("paksign", "mrr", "all")
    jbar, j2bar = mean_of([R["J", "paksign"], R["J-s1", "paksign"]]), mean_of([R["J2", "paksign"], R["J2-s1", "paksign"]])
    dm = 100 * cells(diff(j2bar, jbar), "mrr", "paksign")
    d = float(np.nanmean(dm))
    d_p = [float(np.nanmean(dm[i])) for i in range(len(PAK_SIGNERS))]
    se_b, s2 = boot_sd(dm), sigma2(c0)
    se = float(np.sqrt(se_b ** 2 + s2))
    pos, neg = sum(x > 0 for x in d_p), sum(x < 0 for x in d_p)
    q1 = ("HELPED" if d > Z * se and pos >= 4 else "HURT" if d < -Z * se and neg >= 4 else "UNCLEAR")
    L += ["", "## Q1: does FDMSE in pretraining help? (primary: PakSign MRR, J2-bar - J-bar)", "",
          f"- d = **{d:+.2f}** points; per signer " + ", ".join(f"{s} {x:+.2f}" for s, x in zip(PAK_SIGNERS, d_p))
          + f" ({pos} of 5 above 0)",
          f"- SE_boot {se_b:.2f}, run noise sigma {np.sqrt(s2):.2f} -> SE {se:.2f}; threshold 1.645 x SE = {Z * se:.2f}",
          f"- **Decision: {q1}**"]

    # Q2
    L += ["", "## Q2: seed noise (same recipe, another pretraining seed)", "", "| metric | J - J-s1 | J2 - J2-s1 | sigma |",
          "|---|---|---|---|"]
    for c in cols:
        L.append(f"| {c[0]} {c[1]} {c[2]} | {level['J'][c] - level['J-s1'][c]:+.2f} | "
                 f"{level['J2'][c] - level['J2-s1'][c]:+.2f} | {np.sqrt(sigma2(c)):.2f} |")
    L += ["", "Earlier J - asl_stgcn_C gaps at 2 shots (FINDINGS_J.md): HFAD all top-1 +7.0, Hassan all top-1 +9.8."]

    # Q3 (descriptive)
    L += ["", "## Q3: attribution (secondary, descriptive)", "",
          "| contrast | what it isolates | test | difference | threshold | reading |", "|---|---|---|---|---|---|"]
    for name, plus, minus, k, what in Q3:
        for c in (c0, ("hfad", "mrr", "all"), ("hassan", "mrr", "all")):
            t = c[0]
            a_ = mean_of([R[x, t] for x in plus])
            b_ = mean_of([R[x, t] for x in minus])
            m_ = 100 * cells(diff(a_, b_), "mrr", t)
            dd, sb = float(np.nanmean(m_)), boot_sd(m_)
            thr = Z * float(np.sqrt(sb ** 2 + k * sigma2(c)))
            L.append(f"| {name} | {what} | {t} MRR | {dd:+.2f} | {thr:.2f} | "
                     f"{'attributable' if abs(dd) > thr else 'within noise'} |")

    # product rule
    harm = {}
    for c in (("hfad", "top1", "all"), ("hassan", "top1", "all")):
        t = c[0]
        m_ = 100 * cells(diff(mean_of([R["J2", t], R["J2-s1", t]]), mean_of([R["J", t], R["J-s1", t]])), "top1", t)
        dd = float(np.nanmean(m_))
        sw = float(np.sqrt((boot_sd(m_)) ** 2 + sigma2(c)))
        harm[t] = (dd, sw, dd < -Z * sw)
    product = q1 == "HELPED" and not any(h[2] for h in harm.values())
    L += ["", "## Product rule", ""] + [f"- {t} all top-1: J2-bar - J-bar {dd:+.2f} (harm threshold {-Z * sw:.2f})"
                                       + (" **HARM**" if h else "") for t, (dd, sw, h) in harm.items()]
    L += [f"- **{'J2 (seed 0) replaces J as the product candidate' if product else 'J stays the product candidate'}**"]
    (out / "FDMSE.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return {"q1": q1, "d": d, "d_p": d_p, "se": se, "product_j2": product}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True, help="the fine-tuning output's results/fdmse_grid folder")
    ap.add_argument("--console", help="fine-tuning console log (default: <grid>/../../rumooz-fdmse-ft_console.log)")
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis_fdmse"))
    a = ap.parse_args(argv)
    grid = Path(a.grid)
    console = Path(a.console) if a.console else grid.parents[1] / "rumooz-fdmse-ft_console.log"
    run(grid, Path(a.out), console)


if __name__ == "__main__":
    main()
