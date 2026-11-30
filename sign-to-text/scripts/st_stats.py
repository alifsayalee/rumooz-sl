r"""Spreadthesign plan scoring (docs/ml/SPREADTHESIGN_FT_PLAN.md §5-8): Q1 (st - dup), Q2 (mix - pair), st - ctrl,
the product rule and the secondaries, from the fine-tuning grid's per-run prediction files.

    .venv\Scripts\python -I scripts\st_stats.py --grid <kernel output>\results\st_grid [--out results\analysis_st]
    .venv\Scripts\python -I scripts\st_stats.py --grid ... --ref-grid <FDMSE fine-tuning output>\results\fdmse_grid  (J2)
    .venv\Scripts\python -I scripts\st_stats.py --freeze-lines      # the hash lines for the plan's Addendum 1

Refuses to run unless (1) every file listed in the plan's Addendum 1 matches its frozen SHA-256 and every file §8
names is listed there, (2) the plan text above Addendum 1 equals the frozen commit's, (3) the PakSign plan has an
Addendum 5 pointing to this plan (its Addendum 4 is the FDMSE look-back of 31 Oct), (4) every run trained on exactly its frozen list (`extra_train_name`,
`extra_train_hash`, train-clip names and counts) and no training clip is a test clip by full relative path, and (5)
`ctrl` seeds 0-2 reproduce the chosen checkpoint's saved runs exactly (J: PakSign Version B `pak_ctrl`; J2: the FDMSE
grid's `j2_C`): bit-identical logits on HFAD, PakSign and Hassan, the same training clips and class order.

Metric (plan §5): reciprocal rank (RR) of the true word among all 100, per clip, averaged over seeds 0-5. HFAD and
Hassan: the mean over clips; PakSign: the mean over its 5 people of their cell-weighted means over words. Primary
summary: the mean of the 3 test sets. SE (plan §6): crossed bootstrap (10,000 replicates, seed 0; each draws the
100 word ids with replacement once, applied in every test set, and PakSign's 5 people) plus seed noise
max(var(d_0..d_5), 0.000139) / 6 (per test set: var / 6, no floor). Values are RR (0-1), not percent.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "ml" / "SPREADTHESIGN_FT_PLAN.md"
PAK_PLAN = ROOT / "docs" / "ml" / "PAKSIGN_TEST_PLAN.md"
GRID_YAML = ROOT / "configs" / "experiments" / "st" / "st_grid.yaml"
LANDMARKS = ROOT / "data" / "landmarks"
KAGGLE_LM_MANIFEST = ROOT / "kaggle_upload" / "rumooz-psl-landmarks" / "parts_manifest.json"
ARMS = ("ctrl", "dup", "st", "pair", "mix")
SHOTS = {"ctrl": 2, "dup": 2, "st": 2, "pair": 0, "mix": 0}
LISTS = {"dup": ("st_dup", "configs/st_dup_takes.csv"), "st": ("st_train", "configs/st_train.csv"),
         "pair": ("st_pair", "configs/st_pair.csv"), "mix": ("st_mix", "configs/st_mix.csv")}
SEEDS = (0, 1, 2, 3, 4, 5)
REPRO_SEEDS = (0, 1, 2)
Z = 1.645
N_BOOT = 10000
FLOOR = 0.000139            # plan §3: single-seed variance of pak_dup - pak_ctrl on the §5 summary (PakSign Version B)
TESTS = ("hfad", "hassan", "paksign")
SUFFIX = {"paksign": "__paksign", "hfad": "", "hassan": "__hassan"}
CKPTS = {  # grid checkpoint -> (name, reference condition, default reference grid) for the reproduction gate (§8)
    "joint_stgcn/joint_stgcn.ckpt": ("J", "pak_ctrl", ROOT / "results" / "kaggle_wania1_rumooz-paksign" / "results"
                                     / "paksign_grid"),
    "j2_stgcn/j2_stgcn.ckpt": ("J2", "j2_C", None),   # the FDMSE fine-tuning output (not run yet): pass --ref-grid
}


# ---------------------------------------------------------------------------------------------- freeze

def text_sha256(path: Path) -> str:
    """SHA-256 with CRLF -> LF (git on Windows may rewrite line endings on checkout), as paksign_eval.text_sha256."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rows(name: str) -> list[dict]:
    with open(ROOT / "configs" / name, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if (r.get("word_id") or "").strip()]


SELECT = {r["word_id"]: r for r in rows("spreadthesign_select.csv")}
FLAG = {w: r["sign_check"] for w, r in SELECT.items()}          # same / variant / none (no used ST clip)
NON_ST = sorted(w for w, r in SELECT.items() if r["use"] != "yes")


def freeze_files() -> list[str]:
    """Every file Addendum 1 records (repo-relative, forward slashes): what plan §8 names, plus (scorer review,
    1 Nov) the other inputs the scorer reads: the 3 test sets, the Kaggle landmark manifest (its sizes enter the
    extra_train_hash candidates) and the reproduction reference runs of the grid's checkpoint."""
    fixed = ["configs/spreadthesign_select.csv", *[p for _, p in LISTS.values()], "scripts/st_trim.py",
             "scripts/st_make_sets.py", "configs/split_overrides.csv", "configs/extra_variants.csv",
             "configs/experiments/st/st_grid.yaml", "scripts/st_stats.py", "tests/test_st.py"]
    npz = [f"data/landmarks/{r['npz_path']}" for r in SELECT.values() if r["use"] == "yes"]
    qc = ["data/qc/spreadthesign/faces.png", *[f"data/qc/spreadthesign/compare_{i:02d}.png" for i in range(1, 11)],
          "data/qc/spreadthesign/trim.png"]
    inputs = ["configs/test_pairs_100.csv", "configs/test_subsets.json", "configs/paksign_test.csv",
              "configs/hassan_test_pairs.csv", "configs/hassan_test_subsets.json",
              KAGGLE_LM_MANIFEST.relative_to(ROOT).as_posix()]
    _, ref_cond, ref_dir = CKPTS[grid_checkpoint()]
    ref = [] if ref_dir is None else [
        f"{ref_dir.relative_to(ROOT).as_posix()}/{ref_cond}__shots-2__seed-{s}{x}"
        for s in REPRO_SEEDS for x in (".json", *[f"{SUFFIX[t]}__{k}" for t in TESTS for k in ("pred.csv", "logits.npy")])]
    return fixed + sorted(npz) + qc + inputs + ref


def freeze_lines() -> list[str]:
    """The hash lines and the plan-commit line of Addendum 1. The plan text must be committed (HEAD) first."""
    missing = [p for p in freeze_files() if not (ROOT / p).is_file()]
    if missing:
        raise SystemExit(f"cannot freeze: {len(missing)} files missing: {missing[:5]}")
    rel = PLAN.relative_to(ROOT).as_posix()
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
        raise SystemExit(f"cannot freeze: {rel} has changes not committed (commit the plan text first)")
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    return ([f"- `{p}` sha256 `{text_sha256(ROOT / p)}`" for p in freeze_files()]
            + [f"- plan text frozen at commit `{commit}`"])


def addenda(text: str) -> tuple[dict, dict, str | None]:
    """-> ({path: sha256}, {checkpoint name: sha256}, frozen commit or None) from Addendum 1."""
    files, ckpts, commit = {}, {}, None
    if "## Addendum 1" in text:
        sec = text.split("## Addendum 1", 1)[1].split("\n## ", 1)[0]
        files.update(re.findall(r"^- `([^`]+)` sha256 `([0-9a-f]{64})`", sec, re.M))
        ckpts.update(re.findall(r"^- ckpt `([^`]+)` sha256 `([0-9a-f]{64})`", sec, re.M))
        m = re.search(r"^- plan text frozen at commit `([0-9a-f]{7,40})`", sec, re.M)
        commit = m.group(1) if m else None
    return files, ckpts, commit


def paksign_addendum_ok(text: str) -> bool:
    """The PakSign plan's Addendum 5 section (up to the next "## " heading) points to this plan."""
    if "## Addendum 5" not in text:
        return False
    return "SPREADTHESIGN_FT_PLAN" in text.split("## Addendum 5", 1)[1].split("\n## ", 1)[0]


def check_frozen(console: Path | None) -> None:
    text = PLAN.read_text(encoding="utf-8")
    if "## Addendum 1" not in text:
        raise SystemExit("refusing to score: the plan has no Addendum 1 (freeze) yet")
    files, ckpts, commit = addenda(text)
    unlisted = [p for p in freeze_files() if p not in files]
    if unlisted:
        raise SystemExit(f"refusing to score: Addendum 1 does not freeze {len(unlisted)} files plan §8 names: "
                         f"{unlisted[:5]}")
    bad = [p for p, h in files.items() if not (ROOT / p).is_file() or text_sha256(ROOT / p) != h]
    if bad:
        raise SystemExit(f"refusing to score: frozen files changed or missing: {bad}")
    if commit is None:
        raise SystemExit("refusing to score: Addendum 1 names no frozen plan commit")
    old = subprocess.run(["git", "show", f"{commit}:docs/ml/SPREADTHESIGN_FT_PLAN.md"], cwd=ROOT, capture_output=True)
    body = lambda t: t.replace("\r\n", "\n").split("\n## Addendum 1", 1)[0]  # noqa: E731
    if old.returncode or body(old.stdout.decode("utf-8")) != body(text):
        raise SystemExit(f"refusing to score: the plan text above Addendum 1 differs from commit {commit}")
    if not paksign_addendum_ok(PAK_PLAN.read_text(encoding="utf-8")):
        raise SystemExit("refusing to score: the PakSign plan has no Addendum 5 pointing to SPREADTHESIGN_FT_PLAN.md")
    if ckpts:   # optional: a checkpoint hash frozen in Addendum 1 is checked against the kernel's console log
        if console is None or not console.exists():
            raise SystemExit("refusing to score: Addendum 1 freezes a checkpoint; pass the fine-tuning --console log")
        log = console.read_text(encoding="utf-8", errors="replace")
        for name, h in ckpts.items():
            seen = re.findall(rf"checkpoint {re.escape(name)}: .*?\(sha256 ([0-9a-f]{{16}})\.\.\.\)", log)
            if not seen or any(s != h[:16] for s in seen):
                raise SystemExit(f"refusing to score: checkpoint {name} loaded with sha256 {seen}, frozen {h[:16]}")
    print(f"freeze check ok ({len(files)} files, {len(ckpts)} checkpoints, plan commit {commit})")


# ---------------------------------------------------------------------------------------------- lists and leaks

def rel_npz(p: str) -> str:
    """'data/landmarks/hassan/x.npz' / 'landmarks/hassan/x.npz' / 'hassan/x.npz' -> 'hassan/x.npz'
    (as rumooz_ml.extra_tests.resolve_npz, relative to the landmarks root)."""
    return re.sub(r"^(data/)?landmarks/", "", str(p).replace("\\", "/"))


def test_paths() -> dict[str, set[str]]:
    """Full relative path (under the landmarks root) of every clip of the 3 test sets."""
    hfad = {re.sub(r"^(data/)?raw/", "", r["hfad_path"].replace("\\", "/")).rsplit(".", 1)[0] + ".npz"
            for r in rows("test_pairs_100.csv") if r.get("hfad_path")}
    return {"hfad": hfad, "paksign": {rel_npz(r["npz_path"]) for r in rows("paksign_test.csv")},
            "hassan": {rel_npz(r["npz_path"]) for r in rows("hassan_test_pairs.csv")}}


def list_rows(arm: str) -> list[dict]:
    return rows(Path(LISTS[arm][1]).name) if arm in LISTS else []


def dictionary_takes() -> list[dict]:
    """The grid's 2-shot dictionary draw (the same for every seed, asserted by st_make_sets.py): the distinct rows of
    st_pair.csv (take 1 + take 2; the 9 deduplicated words: take 1 once)."""
    seen, out = set(), []
    for r in rows("st_pair.csv"):
        k = (r["npz_path"], r["start_frame"], r["end_frame"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def expected_train(arm: str) -> list[str]:
    """The training clips of one arm (full relative paths, a multiset): the 2-shot draw (shots 2) + its extra list."""
    main = dictionary_takes() if SHOTS[arm] == 2 else []
    return [rel_npz(r["npz_path"]) for r in main + list_rows(arm)]


def _sizes_from_manifest(path: Path) -> dict[str, int]:
    if not Path(path).is_file():
        return {}
    man = json.loads(Path(path).read_text(encoding="utf-8"))
    return {f["path"]: int(f["size"]) for f in man.get("files", []) if "size" in f}


def list_hashes(arm: str, lm_root: Path = LANDMARKS, kaggle_manifest: Path = KAGGLE_LM_MANIFEST) -> set[str]:
    """The `extra_train_hash` rumooz_ml.extra_train.load_extra_train gives this arm's frozen list (kind pairs_csv:
    sha1(name:kind) + the list's hash, which is sha1(CSV bytes + "<npz name>:<size>;" per row)). Several are accepted,
    all of the same frozen content: the CSV with LF or CRLF line ends (the code dataset is copied from a Windows
    checkout), and npz sizes of the local landmarks or of the Kaggle landmark copy (rumooz-psl-landmarks stores the
    dictionary npz face-stripped: package_for_kaggle.strip_face_npz; the ST clips are uploaded unchanged)."""
    name, rel = LISTS[arm]
    raw = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
    paths = [rel_npz(r["npz_path"]) for r in list_rows(arm)]
    local = {p: (Path(lm_root) / p).stat().st_size for p in paths if (Path(lm_root) / p).is_file()}
    missing = [p for p in paths if p not in local]
    if missing:
        raise SystemExit(f"refusing to score: {len(missing)} npz of {rel} missing under {lm_root} (first {missing[0]})")
    kag = _sizes_from_manifest(kaggle_manifest)
    return {pairs_csv_hash(name, body, [(Path(p).name, sizes[p]) for p in paths])
            for body in (raw, raw.replace(b"\n", b"\r\n")) for sizes in (local, {p: kag.get(p, local[p]) for p in paths})}


def pairs_csv_hash(name: str, csv_bytes: bytes, name_sizes: list[tuple[str, int]]) -> str:
    """rumooz_ml.extra_train.load_extra_train's hash of a kind-pairs_csv list (via extra_tests.load_test_set)."""
    h = hashlib.sha1(csv_bytes)
    for n, size in name_sizes:
        h.update(f"{n}:{size};".encode())
    o = hashlib.sha1(f"{name}:pairs_csv".encode())
    o.update(h.hexdigest()[:12].encode())
    return o.hexdigest()[:12]


def grid_checkpoint() -> str:
    import yaml

    g = yaml.safe_load(GRID_YAML.read_text(encoding="utf-8"))
    ck = {c["ckpt"] for c in g["conditions"].values()}
    if len(ck) != 1 or next(iter(ck)) not in CKPTS:
        raise SystemExit(f"refusing to score: the grid's conditions use checkpoints {sorted(ck)}")
    return next(iter(ck))


def check_lists() -> None:
    """No list clip is a test clip (full relative path); training clips come only from the dictionary and ST."""
    tp = set().union(*test_paths().values())
    for arm in ARMS:
        exp = expected_train(arm)
        leaked = sorted(set(exp) & tp)
        if leaked:
            raise SystemExit(f"refusing to score: {arm} trains on {len(leaked)} test clips: {leaked[:3]}")
        other = [p for p in exp if not p.startswith(("psl_dictionary/", "spreadthesign/clips/"))]
        if other:
            raise SystemExit(f"refusing to score: {arm} trains on clips outside the dictionary / ST: {other[:3]}")


SAME = ("train_cfg", "loader_cfg", "select_kw", "env", "data_hash", "git_commit", "config_file", "eval_pad")


def settings(rec: dict) -> dict:
    """What every run of the grid must share (scorer review, 1 Nov): training, loader and selection settings,
    environment, data and code, and the spec without the arm's extra list."""
    spec = {k: v for k, v in (rec.get("spec") or {}).items() if k != "extra_train"}
    return {**{k: rec.get(k) for k in SAME}, "spec": spec}


def check_run(rec: dict, arm: str, seed: int, ckpt: str, hashes: dict[str, set[str]]) -> None:
    """One run's JSON against its frozen list (plan §5, §8; review M6, L7)."""
    stem = f"{arm}__shots-{SHOTS[arm]}__seed-{seed}"
    if (rec.get("condition"), str(rec.get("shots")), rec.get("seed")) != (arm, str(SHOTS[arm]), seed):
        raise SystemExit(f"refusing to score: {stem}.json is run {rec.get('condition')} {rec.get('shots')} {rec.get('seed')}")
    if (rec.get("spec") or {}).get("ckpt") != ckpt:
        raise SystemExit(f"refusing to score: {stem} used checkpoint {(rec.get('spec') or {}).get('ckpt')}, grid {ckpt}")
    exp = expected_train(arm)
    names, want = Counter(c.split("#")[0] for c in rec.get("train_clips", [])), Counter(Path(p).name for p in exp)
    if names != want:
        raise SystemExit(f"refusing to score: {stem} trained on clips other than its frozen lists (extra: "
                         f"{sorted(names - want)[:3]}, missing: {sorted(want - names)[:3]})")
    n_main = len(dictionary_takes()) if SHOTS[arm] == 2 else 0
    if rec.get("n_train") != len(exp):
        raise SystemExit(f"refusing to score: {stem} n_train {rec.get('n_train')}, expected {len(exp)}")
    if arm in LISTS:
        got = (rec.get("extra_train_name"), rec.get("n_train_main"), rec.get("n_extra_train"))
        if got != (LISTS[arm][0], n_main, len(list_rows(arm))):
            raise SystemExit(f"refusing to score: {stem} extra list / counts {got}, expected "
                             f"{(LISTS[arm][0], n_main, len(list_rows(arm)))}")
        if rec.get("extra_train_hash") not in hashes[arm]:
            raise SystemExit(f"refusing to score: {stem} extra_train_hash {rec.get('extra_train_hash')} is not the "
                             f"frozen {LISTS[arm][1]}'s {sorted(hashes[arm])}")
    elif "extra_train_name" in rec:
        raise SystemExit(f"refusing to score: {stem} has an extra list {rec['extra_train_name']}")


# ---------------------------------------------------------------------------------------------- data

PAK = {Path(r["npz_path"]).name: r for r in rows("paksign_test.csv")}
PAK_WORDS = sorted({r["word_id"] for r in PAK.values()})
PAK_SIGNERS = sorted({r["signer"] for r in PAK.values()})
SUBSETS = {"hfad": json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8")),
           "hassan": json.loads((ROOT / "configs/hassan_test_subsets.json").read_text(encoding="utf-8"))}
METRICS = ("rr", "top1", "top5", "t11", "nonst", "tie")


def clip_metrics(pred_csv: Path, logits_npy: Path, classes: list[str]) -> dict:
    """npz name -> {"word", "rr", "top1", "top5", "t11", "nonst", "tie"} (rows of pred_csv; logits in the same
    order). rr = 1 / rank of the true word among all classes (a tie counts for the model); t11 = top-1 among the 11
    PakSign words; nonst = the top-1 guess is one of the words without a used ST clip; tie = another word has
    exactly the true word's logit (reported). Refuses non-finite logits (a NaN row would rank first)."""
    lg = np.load(logits_npy, allow_pickle=False)
    if not np.isfinite(lg).all():
        raise SystemExit(f"refusing to score: {Path(logits_npy).name} has {int((~np.isfinite(lg)).sum())} "
                         f"non-finite logits")
    with open(pred_csv, encoding="utf-8") as f:
        rs = list(csv.DictReader(f))
    assert len(rs) == len(lg), (pred_csv, len(rs), len(lg))
    cid = {c: i for i, c in enumerate(classes)}
    w11 = np.array([cid[w] for w in PAK_WORDS if w in cid])
    nonst = {cid[w] for w in NON_ST if w in cid}
    out = {}
    for r, z in zip(rs, lg):
        y = cid[r["word_id"]]
        rank = int((z > z[y]).sum()) + 1
        out[r["npz"]] = {"word": r["word_id"], "rr": 1.0 / rank, "top1": float(rank == 1), "top5": float(rank <= 5),
                         "t11": float(w11[np.argmax(z[w11])] == y) if r["word_id"] in PAK_WORDS else float("nan"),
                         "nonst": float(int(np.argmax(z)) in nonst), "tie": float(int((z == z[y]).sum()) > 1)}
    assert len(out) == len(rs), f"{pred_csv}: clip names repeat"
    return out


def load_grid(grid: Path, ckpt: str, hashes: dict[str, set[str]]) -> tuple[dict, list[str]]:
    """-> ({arm: {test: {"names", "words", metric: (n_seeds, n_clips) array}}}, class order). Checks every run."""
    tp = {t: {Path(p).name for p in ps} for t, ps in test_paths().items()}
    R, classes, first = {}, None, None
    for arm in ARMS:
        R[arm] = {}
        per_test = {t: [] for t in TESTS}
        for s in SEEDS:
            stem = f"{arm}__shots-{SHOTS[arm]}__seed-{s}"
            f = grid / f"{stem}.json"
            if not f.is_file():
                raise SystemExit(f"refusing to score: run {stem} missing in {grid}")
            rec = json.loads(f.read_text(encoding="utf-8"))
            check_run(rec, arm, s, ckpt, hashes)
            first = first or (stem, settings(rec))
            if settings(rec) != first[1]:
                diff = [k for k, v in settings(rec).items() if v != first[1][k]]
                raise SystemExit(f"refusing to score: {stem} differs from {first[0]} in {diff}")
            classes = classes or rec["class_order"]
            if rec["class_order"] != classes or len(classes) != 100:
                raise SystemExit(f"refusing to score: {stem} has another class order")
            train = {c.split("#")[0] for c in rec["train_clips"]}
            for t in TESTS:
                m = clip_metrics(grid / f"{stem}{SUFFIX[t]}__pred.csv", grid / f"{stem}{SUFFIX[t]}__logits.npy", classes)
                if set(m) != tp[t]:
                    raise SystemExit(f"refusing to score: {stem} scored {len(m)} {t} clips, the test set has {len(tp[t])}")
                if set(m) & train:
                    raise SystemExit(f"refusing to score: {stem} scored on its own training clips {sorted(set(m) & train)[:3]}")
                per_test[t].append(m)
        for t in TESTS:
            names = sorted(per_test[t][0])
            R[arm][t] = {"names": names, "words": [per_test[t][0][n]["word"] for n in names],
                         **{k: np.array([[d[n][k] for n in names] for d in per_test[t]]) for k in METRICS}}
    return R, classes


# ---------------------------------------------------------------------------------------------- reproduction gate

def reproduction(grid: Path, ref_grid: Path, ref_cond: str) -> tuple[bool, list[str]]:
    """ctrl seeds 0-2 vs the checkpoint's saved runs: bit-identical logits on every test set, same training clips
    and class order (plan §8: "exactly, per seed")."""
    ok, L = True, []
    for s in REPRO_SEEDS:
        a, b = grid / f"ctrl__shots-2__seed-{s}", ref_grid / f"{ref_cond}__shots-2__seed-{s}"
        need = [Path(f"{b}{x}") for x in (".json", *[f"{SUFFIX[t]}__{k}" for t in TESTS for k in ("pred.csv", "logits.npy")])]
        if any(not p.is_file() for p in need):
            return False, L + [f"- seed {s}: reference file {next(p for p in need if not p.is_file())} not found"]
        ja, jb = (json.loads(Path(f"{x}.json").read_text(encoding="utf-8")) for x in (a, b))
        same = {"train clips": ja["train_clips"] == jb["train_clips"], "class order": ja["class_order"] == jb["class_order"],
                **{k: ja.get(k) == jb.get(k) for k in ("train_cfg", "loader_cfg", "select_kw")}}
        diffs = []
        for t in TESTS:
            la = np.load(f"{a}{SUFFIX[t]}__logits.npy", allow_pickle=False)
            lb = np.load(f"{b}{SUFFIX[t]}__logits.npy", allow_pickle=False)
            na, nb = ([r["npz"] for r in csv.DictReader(open(f"{x}{SUFFIX[t]}__pred.csv", encoding="utf-8"))] for x in (a, b))
            eq = la.shape == lb.shape and na == nb and bool(np.array_equal(la, lb))
            same[f"{t} logits"] = eq
            diffs.append(f"{t} max |diff| {float(np.abs(la - lb).max()) if la.shape == lb.shape else float('nan'):.3g}")
        ok &= all(same.values())
        L.append(f"- seed {s}: " + ("identical" if all(same.values()) else
                                    "DIFFERENT: " + ", ".join(k for k, v in same.items() if not v)) + f" ({'; '.join(diffs)})")
    return ok, L


# ---------------------------------------------------------------------------------------------- statistics

class Index:
    """Per test set: word index (into the 100 classes) and PakSign person index of each clip, in R's clip order."""

    def __init__(self, R: dict, classes: list[str]):
        self.wid = {w: i for i, w in enumerate(classes)}
        self.nw, self.np = len(classes), len(PAK_SIGNERS)
        any_arm = R[ARMS[0]]
        self.w = {t: np.array([self.wid[w] for w in any_arm[t]["words"]]) for t in TESTS}
        self.p = {t: np.array([PAK_SIGNERS.index(PAK[n]["signer"]) if t == "paksign" else 0
                               for n in any_arm[t]["names"]]) for t in TESTS}
        self.words = {t: any_arm[t]["words"] for t in TESTS}
        self.names = {t: any_arm[t]["names"] for t in TESTS}
        rng = np.random.default_rng(0)
        self.cw = np.empty((N_BOOT, self.nw))
        self.cp = np.empty((N_BOOT, self.np))
        for b in range(N_BOOT):   # one replicate: the 100 word ids with replacement, then PakSign's 5 people
            self.cw[b] = np.bincount(rng.integers(0, self.nw, self.nw), minlength=self.nw)
            self.cp[b] = np.bincount(rng.integers(0, self.np, self.np), minlength=self.np)

    def agg(self, t: str, v: np.ndarray, keep: np.ndarray | None = None, boot: bool = False) -> np.ndarray:
        """The §5 test-set value of per-clip values v, with word counts (and person counts) of each bootstrap
        replicate (boot) or all ones. HFAD / Hassan: the mean over clips; PakSign: the mean over people of their
        means over words of the cell means. -> (B,) array (nan where a replicate holds no clip)."""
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
            present = (n > 0).astype(float)
            m = ((s / np.maximum(n, 1)) @ cw.T) / (present @ cw.T)        # (people, B): mean over drawn words
            ok = np.isfinite(m)
            return (cp.T * np.where(ok, m, 0)).sum(0) / (cp.T * ok).sum(0)

    def keep(self, t: str, flag: str | None = None, person: str | None = None, subset: str | None = None):
        k = np.ones(len(self.words[t]), bool)
        if flag is not None:
            k &= np.array([FLAG[w] == flag for w in self.words[t]])
        if person is not None:
            k &= np.array([PAK[n]["signer"] == person for n in self.names[t]]) if t == "paksign" else person == t
        if subset is not None:
            k &= np.array([w in set(SUBSETS[t][subset]) for w in self.words[t]])
        return k


def contrast(R: dict, I: Index, a: str, b: str, metric: str = "rr", floor: bool = True,
             keep: dict | None = None) -> dict:
    """a - b (plan §6): d, d_t, SE_boot(,t) from the crossed bootstrap, seed noise, SE(,t)."""
    nS = len(SEEDS)
    out = {"a": a, "b": b, "metric": metric, "t": {}}
    boots, seed_d = [], []
    for t in TESTS:
        k = (keep or {}).get(t)
        if k is not None and not k.any():
            continue
        A, B = R[a][t][metric], R[b][t][metric]
        v = A.mean(0) - B.mean(0)
        d_t = float(I.agg(t, v, k)[0])
        bt = I.agg(t, v, k, boot=True)
        ds = np.array([float(I.agg(t, A[s] - B[s], k)[0]) for s in range(nS)])
        s2_t = float(np.var(ds, ddof=1)) / nS
        se_bt = float(np.nanstd(bt))
        out["t"][t] = {"d": d_t, "se_boot": se_bt, "seed_var": float(np.var(ds, ddof=1)), "d_s": ds.tolist(),
                       "se": float(np.sqrt(se_bt ** 2 + s2_t)), "n_undefined": int(np.isnan(bt).sum())}
        boots.append(bt)
        seed_d.append(ds)
    ts = list(out["t"])
    bs = np.mean(boots, axis=0)
    ds = np.mean(seed_d, axis=0)
    var = float(np.var(ds, ddof=1))
    s2 = (max(var, FLOOR) if floor else var) / nS
    se_b = float(np.nanstd(bs))
    out.update(d=float(np.mean([out["t"][t]["d"] for t in ts])), se_boot=se_b, seed_var=var, d_s=ds.tolist(),
               se=float(np.sqrt(se_b ** 2 + s2)), n_undefined=int(np.isnan(bs).sum()), tests=ts)
    return out


def decide(c: dict) -> str:
    """Plan §6, Q1 rule (Q2 uses the same machinery)."""
    d, se, t = c["d"], c["se"], c["t"]
    pos, neg = sum(x["d"] > 0 for x in t.values()), sum(x["d"] < 0 for x in t.values())
    if d > Z * se and pos >= 2 and not any(x["d"] < -Z * x["se"] for x in t.values()):
        return "HELPED"
    if d < -Z * se and neg >= 2 and not any(x["d"] > Z * x["se"] for x in t.values()):
        return "HURT"
    return "UNCLEAR"


def contrast_lines(c: dict, sym: str = "d") -> list[str]:
    L = [f"- {sym} = **{c['d']:+.4f}** (SE {c['se']:.4f} = sqrt(boot {c['se_boot']:.4f}^2 + seed "
         f"max({c['seed_var']:.6f}, {FLOOR}) / {len(SEEDS)}); threshold 1.645 SE = {Z * c['se']:.4f})",
         "", f"| test set | {sym}_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |", "|---|---|---|---|---|---|---|"]
    for t, x in c["t"].items():
        L.append(f"| {t} | {x['d']:+.4f} | {x['se_boot']:.4f} | {x['seed_var']:.6f} | {x['se']:.4f} | {Z * x['se']:.4f} | "
                 + ", ".join(f"{v:+.3f}" for v in x["d_s"]) + " |")
    L.append(f"| **summary** | {c['d']:+.4f} | {c['se_boot']:.4f} | {c['seed_var']:.6f} | {c['se']:.4f} | "
             f"{Z * c['se']:.4f} | " + ", ".join(f"{v:+.3f}" for v in c["d_s"]) + " |")
    if c["n_undefined"]:
        L.append(f"\n({c['n_undefined']} of {N_BOOT} replicates drew no clip of some test set and are left out)")
    return L


# ---------------------------------------------------------------------------------------------- analysis

def run(grid: Path, out: Path, ref_grid: Path | None = None, console: Path | None = None, check_freeze: bool = True,
        check_repro: bool = True, lm_root: Path = LANDMARKS, kaggle_manifest: Path = KAGGLE_LM_MANIFEST) -> dict:
    """check_freeze=False is for the tests on fake grids only (the plan has no Addendum 1 while they are written)."""
    if check_freeze:
        check_frozen(console)
    grid = Path(grid)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = grid_checkpoint()
    ck_name, ref_cond, ref_default = CKPTS[ckpt]
    check_lists()
    hashes = {arm: list_hashes(arm, lm_root, kaggle_manifest) for arm in LISTS}
    R, classes = load_grid(grid, ckpt, hashes)
    L = ["# Spreadthesign plan: results (docs/ml/SPREADTHESIGN_FT_PLAN.md)", "",
         f"Grid: `{grid}`; checkpoint {ck_name} (`{ckpt}`). Values are reciprocal rank (RR, 0-1) or shares; seeds "
         f"{SEEDS[0]}-{SEEDS[-1]} averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.", "",
         "Leak guard: every run trained on exactly its frozen list (names, counts, extra_train_hash); no list clip is "
         "a test clip by full relative path.", ""]

    ref = Path(ref_grid) if ref_grid else ref_default
    if ref is None:
        raise SystemExit(f"checkpoint {ck_name}: pass --ref-grid (the FDMSE grid output with the {ref_cond} runs)")
    ok, rl = reproduction(grid, ref, ref_cond)
    L += [f"## Reproduction gate (ctrl seeds 0-2 vs `{ref}` {ref_cond})", ""] + rl
    if check_repro and not ok:
        (out / "ST.md").write_text("\n".join(L + ["", "**STOPPED: ctrl does not reproduce the saved runs exactly.**"])
                                   + "\n", encoding="utf-8")
        raise SystemExit(f"ctrl does not reproduce the saved {ck_name} runs exactly: see {out / 'ST.md'}")

    I = Index(R, classes)

    # levels
    cols = [("summary", "rr", None), ("hfad", "rr", None), ("hassan", "rr", None), ("paksign", "rr", None),
            ("hfad", "top1", None), ("hfad", "top1", "clean"), ("hassan", "top1", None), ("hassan", "top1", "clean"),
            ("paksign", "top1", None), ("paksign", "top5", None), ("paksign", "t11", None)]

    def level(arm, t, m, sub):
        if t == "summary":
            return float(np.mean([level(arm, x, m, sub) for x in TESTS]))
        return float(I.agg(t, R[arm][t][m].mean(0), I.keep(t, subset=sub) if sub else None)[0])

    lv = {a: {c: level(a, *c) for c in cols} for a in ARMS}
    head = [f"{t} {m}" + (f" {s}" if s else "") for t, m, s in cols]
    L += ["", "## Levels (optimistic: HFAD / Hassan reused ~25 times)", "", "| arm | " + " | ".join(head) + " |",
          "|---|" + "---|" * len(cols)] + [f"| {a} | " + " | ".join(f"{lv[a][c]:.4f}" for c in cols) + " |" for a in ARMS]
    with open(out / "levels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", *[h.replace(" ", "_") for h in head]])
        for a in ARMS:
            w.writerow([a, *[round(lv[a][c], 6) for c in cols]])
    ties = {"rows": int(sum(R[a][t]["tie"].size for a in ARMS for t in TESTS)),
            "ties": int(sum(R[a][t]["tie"].sum() for a in ARMS for t in TESTS))}
    L += ["", f"Rows where another word has exactly the true word's logit (a tie counts for the model): "
              f"{ties['ties']} of {ties['rows']}"]

    # Q1, Q2, st - ctrl
    q1c, q2c, tot = contrast(R, I, "st", "dup"), contrast(R, I, "mix", "pair"), contrast(R, I, "st", "ctrl")
    q1, q2r = decide(q1c), decide(q2c)
    q2 = {"HELPED": "a second person beats a second take", "HURT": "a second take beats a second person"}.get(
        q2r, "no clear difference")
    L += ["", "## Q1: one ST clip per word vs repeating a dictionary clip (d = st - dup, RR)", ""] + contrast_lines(q1c)
    L += ["", f"**Q1: {q1}**" + (" (UNCLEAR is not \"no effect\": the design detects about 0.036 RR reliably)"
                                  if q1 == "UNCLEAR" else "")]
    L += ["", "## Q2: second person vs second take (e = mix - pair, RR)", ""] + contrast_lines(q2c, "e")
    L += ["", f"**Q2: {q2r} -> {q2}**"]
    L += ["", "## st - ctrl (the practical total effect, RR; reported, not decisive)", ""] + contrast_lines(tot)

    # product rule
    harm = {}
    for t in TESTS:
        c = contrast(R, I, "st", "ctrl", "top1", floor=False, keep={x: (None if x == t else np.zeros(0, bool))
                                                                  for x in TESTS})
        x = c["t"][t]
        harm[t] = (x["d"], x["se"], x["d"] < -Z * x["se"])
    product = q1 == "HELPED" and not any(h[2] for h in harm.values())
    L += ["", "## Product rule", "", f"- Q1 = {q1}"]
    L += [f"- {t} all-words top-1, st - ctrl: {d:+.4f} (harm below {-Z * se:+.4f})" + (" **HARM**" if h else "")
          for t, (d, se, h) in harm.items()]
    L += [f"- **{'ST clips join the product fine-tuning recipe (after a PSL-fluent review of the 24 variant words)' if product else 'ST clips do not join the product recipe'}**"]

    # secondaries (descriptive)
    L += ["", "## Secondary (descriptive, not decisive)", "", "### Hassan alone (already cut to the sign)", "",
          f"- d (st - dup) {q1c['t']['hassan']['d']:+.4f}, SE_t {q1c['t']['hassan']['se']:.4f}; "
          f"e (mix - pair) {q2c['t']['hassan']['d']:+.4f}, SE_t {q2c['t']['hassan']['se']:.4f}"]
    L += ["", "### By the true word's same-sign flag (RR)", "", "| flag | contrast | " + " | ".join(TESTS) + " | mean |",
          "|---|---|" + "---|" * (len(TESTS) + 1)]
    flags = {}
    for fl in ("same", "variant", "none"):
        for name, (a, b) in (("d = st - dup", ("st", "dup")), ("e = mix - pair", ("mix", "pair"))):
            vals = {}
            for t in TESTS:
                k = I.keep(t, flag=fl)
                vals[t] = float(I.agg(t, R[a][t]["rr"].mean(0) - R[b][t]["rr"].mean(0), k)[0]) if k.any() else float("nan")
            flags[(fl, name)] = vals
            L.append(f"| {fl} | {name} | " + " | ".join(f"{vals[t]:+.4f}" if vals[t] == vals[t] else "-" for t in TESTS)
                     + f" | {np.nanmean(list(vals.values())):+.4f} |")
    people = [("HFAD", "hfad", None), ("Hassan", "hassan", None)] + [(p, "paksign", p) for p in PAK_SIGNERS]
    L += ["", "### Per person (RR / top-1)", "", "| person | " + " | ".join(ARMS) + " | d = st - dup | e = mix - pair |",
          "|---|" + "---|" * (len(ARMS) + 2)]
    for lab, t, p in people:
        k = I.keep(t, person=p) if p else None
        val = {a: (float(I.agg(t, R[a][t]["rr"].mean(0), k)[0]), float(I.agg(t, R[a][t]["top1"].mean(0), k)[0]))
               for a in ARMS}
        L.append(f"| {lab} | " + " | ".join(f"{val[a][0]:.3f} / {val[a][1]:.3f}" for a in ARMS)
                 + f" | {val['st'][0] - val['dup'][0]:+.4f} | {val['mix'][0] - val['pair'][0]:+.4f} |")
    true_share = {t: float(np.mean([w in NON_ST for w in I.words[t]])) for t in TESTS}
    L += ["", f"### Share of top-1 guesses on the {len(NON_ST)} words without an ST clip ({', '.join(SELECT[w]['english_label'] for w in NON_ST)})",
          "", "| arm | " + " | ".join(TESTS) + " |", "|---|" + "---|" * len(TESTS)]
    L += [f"| {a} | " + " | ".join(f"{R[a][t]['nonst'].mean():.3f}" for t in TESTS) + " |" for a in ARMS]
    L.append("| (true share of those words) | " + " | ".join(f"{true_share[t]:.3f}" for t in TESTS) + " |")

    res = {"checkpoint": ck_name, "reproduced": ok, "ties": ties, "q1": q1, "q2": q2r, "q2_reading": q2, "product": product,
           "q1_contrast": q1c, "q2_contrast": q2c, "st_minus_ctrl": tot,
           "harm_top1": {t: {"d": d, "se": se, "harm": h} for t, (d, se, h) in harm.items()},
           "levels": {a: {" ".join(x for x in c if x): v for c, v in lv[a].items()} for a in ARMS},
           "flags": {f"{fl} {n}": v for (fl, n), v in flags.items()}}
    (out / "st_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "ST.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", help="the fine-tuning output's results/st_grid folder")
    ap.add_argument("--ref-grid", help="reproduction reference (default for J: the PakSign Version B paksign_grid "
                                       "output; for J2: required, the FDMSE fine-tuning output's fdmse_grid)")
    ap.add_argument("--console", help="fine-tuning console log (needed only if Addendum 1 freezes a checkpoint)")
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis_st"))
    ap.add_argument("--freeze-lines", action="store_true", help="print the Addendum 1 hash lines (plan §8) and exit")
    a = ap.parse_args(argv)
    if a.freeze_lines:
        print("\n".join(freeze_lines()))
        return
    if not a.grid:
        ap.error("--grid is required")
    run(Path(a.grid), Path(a.out), Path(a.ref_grid) if a.ref_grid else None, Path(a.console) if a.console else None)


if __name__ == "__main__":
    main()
