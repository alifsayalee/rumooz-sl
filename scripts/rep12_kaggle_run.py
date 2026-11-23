"""HFAD replication plan on Kaggle (docs/ml/HFAD_REP12_PLAN.md §5, §8, §11): set up landmarks and checkpoint J as
scripts/rep_kaggle_run.py / arm_kaggle_run.py do, add the PakSign and Hassan test clips (final look only), person205's
100 frozen test files (rumooz-rep-data) and the repaired replication files (rumooz-rep12-data), refuse to start unless
the design record equals the design recomputed from the roles and intake files, every file the run needs is there
with its frozen SHA-256 and every test set has exactly its clips; then run the grid. NO METRIC reaches the console.

    python -u scripts/rep12_kaggle_run.py [--config configs/experiments/rep12/rep12_grid.yaml] [--workers 4]
    python -u scripts/rep12_kaggle_run.py --config configs/experiments/rep12/rep12_stage1.yaml   (Stage 1 kernel)

Inputs (attached to the kernel, found under /kaggle/input at any depth):
  rumooz-psl-landmarks   dictionary + HFAD landmarks (face-stripped; merged and checked against its parts manifest)
  rumooz-paksign-data    flat: the 273 PakSign test clips, Hassan's 41 clip npz and paksign_manifest_used.csv (look)
  rumooz-rep-data        flat: person205 files + rep_data_manifest.csv (only his 100 frozen test files are used)
  rumooz-rep12-data      flat: the repaired replication files the lists and tests use ('/' -> '__') +
                         rep12_data_manifest.csv (scripts/rep12_kaggle_kernels.py)
  checkpoint             joint_stgcn.ckpt (J)

How the grid runs. one_K rotates by seed (plan §5: seed s trains on the TRAIN signer of rank (s mod K) + 1), so each
rank is its own condition (one_K_r<r>) run only on its seeds; scripts/train_grid.py has no per-condition seeds, so
this wrapper starts W worker threads; each runs train_grid.py in its claim mode (--claim --no-collect, as train_grid's
own workers) on one group after another: one group per one_K rank (--conditions one_K_r<r> --seeds <its seeds>),
then ctrl, dup_K, rep_K on seeds 0-5. Claims are atomic per run, so every run is trained once; a group whose runs are
all done or claimed is skipped. After the first pass, runs that failed (no JSON) are tried once more. No collect step:
no results.csv, no aggregate.md is written.

Console hygiene (plan §8, review H1): every trainer line goes to results/SEALED_train_grid_console.log; the console
shows progress, counts, hashes and losses only (console_line): a "[result]" line keeps only its run name and its loss
part, a "[result-extra]" line only its run name, test-set name and clip count; the aggregate table and every other line
with a metric word are hidden. Nobody opens a run JSON, *_pred.csv, logits, train_grid*.log or the sealed log before
scripts/rep12_stats.py has passed its gates.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import rep12_common as rc  # noqa: E402

MANIFEST = "rep12_data_manifest.csv"
REP_MANIFEST = "rep_data_manifest.csv"
PAK_MARKER = "paksign_manifest_used.csv"     # = scripts/paksign_kaggle_run.MARKER
SEALED_LOG = "SEALED_train_grid_console.log"

# ------------------------------------------------------------------------------------------- console hygiene
SHOW = ("[data]", "[extra-test]", "[extra-train]", "[grid]", "[run]", "[progress]", "[workers]", "===", "stage 1:",
        "stage 2:", "epoch ", "WARNING", "Traceback", "File \"", "checkpoint ")
HIDE_WORDS = re.compile(r"top-?\d|acc|\brr\b|\bmrr\b|recall|correct|result|\|")
ERROR_LINE = re.compile(r"^\w*(Error|Exception)\b")
WTAG = re.compile(r"^(\[w\d+\] )")
_N = r"(?:-?\d+(?:\.\d+)?|-?nan|-?inf)"
RESULT = re.compile(r"^\[result\] (\S+) shots=(\S+) seed=(\d+): .* \| (train-set loss \(eval mode, no aug\) "
                    rf"{_N}->{_N} \(after BN recal {_N}\); epoch loss {_N}->{_N}, step loss {_N}->{_N} \({_N}s\))$")
RESULT_EXTRA = re.compile(r"^\[result-extra\] (\S+) shots=(\S+) seed=(\d+) ([a-z0-9_]+): top1/top5 \S+ \(n=(\d+)\)")


def console_line(line: str) -> str | None:
    """The text a trainer output line may show on the Kaggle console, or None (hidden: it goes to the sealed log
    only). rumooz_ml/train.py run_one prints "[result] <run>: all top1/top5 ... | train-set loss ...; epoch loss ...,
    step loss ... (Ns)" and "[result-extra] <run> <set>: top1/top5 a/b (n=N) ..."; scripts/train_grid.py prints the
    aggregate table ("| ... |"). Those are rewritten to their run name, counts and losses, or hidden."""
    s = line.rstrip("\r\n").strip()
    if not s:
        return None
    m = WTAG.match(s)
    tag, s = (m.group(1), s[m.end():]) if m else ("", s)
    if s.startswith("[result]"):
        r = RESULT.match(s)
        return f"{tag}[result] {r.group(1)} shots={r.group(2)} seed={r.group(3)}: metrics sealed | {r.group(4)}" \
            if r else None
    if s.startswith("[result-extra]"):
        r = RESULT_EXTRA.match(s)
        return (f"{tag}[result-extra] {r.group(1)} shots={r.group(2)} seed={r.group(3)} {r.group(4)}: metrics sealed "
                f"(n={r.group(5)})") if r else None
    if HIDE_WORDS.search(s.lower()):
        return None
    return tag + s if (s.startswith(SHOW) or ERROR_LINE.match(s)) else None


class Console:
    """Thread-safe: every line to the sealed log, the allowed text to the console; counts the hidden lines."""

    def __init__(self, sealed: Path, out=print):
        sealed.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(sealed, "a", encoding="utf-8")
        self.out, self.hidden, self.lock = out, 0, threading.Lock()

    def feed(self, line: str) -> None:
        with self.lock:
            self.log.write(line if line.endswith("\n") else line + "\n")
            self.log.flush()
            shown = console_line(line)
            if shown is None:
                self.hidden += 1
            else:
                self.out(shown, flush=True)

    def say(self, text: str) -> None:
        with self.lock:
            self.out(text, flush=True)

    def close(self) -> None:
        self.log.close()


# ------------------------------------------------------------------------------------------- the run plan

def job_groups(d: dict) -> list[tuple[list[str], list[int]]]:
    """Groups of (conditions, seeds) whose cross product is exactly a set of the design's runs: one group per one_K
    rank first (the big runs start early), then every arm that runs on all seeds."""
    rot = [(a, d["runs"][a]) for a in d["arms"] if d["arms"][a]["kind"] == "one"]
    full = [a for a in d["arms"] if d["arms"][a]["kind"] != "one"]
    groups = [([a], list(seeds)) for a, seeds in rot if seeds]
    if full:
        assert all(d["runs"][a] == list(rc.SEEDS) for a in full), d["runs"]
        groups.append((full, list(rc.SEEDS)))
    got = sorted((c, s) for cs, ss in groups for c in cs for s in ss)
    assert got == sorted(rc.run_stems(d)), (got, rc.run_stems(d))
    return groups


def finished(out_dir: Path, stems: list[str]) -> int:
    """Number of finished runs = run JSON files (by name only; never opened)."""
    return sum((out_dir / f"{s}.json").exists() for s in stems)


def remove_stale_claims(out_dir: Path) -> int:
    """As train_grid.spawn_workers: claim files with no run JSON next to them (a stopped earlier session)."""
    n = 0
    for c in Path(out_dir).glob("*.claim"):
        if not (Path(out_dir) / (c.stem + ".json")).exists():
            c.unlink()
            n += 1
    return n


def stream(cmd: list[str], con: Console, env: dict | None = None) -> int:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env=dict(env or os.environ, PYTHONUNBUFFERED="1"))
    for line in p.stdout:
        con.feed(line)
    return p.wait()


def run_grid(d: dict, base_cmd: list[str], out_dir: Path, con: Console, workers: int, every_s: float = 120.0,
             runner=stream) -> int:
    """W worker threads, each running train_grid.py (claim mode) on the job groups in turn; a second pass for runs
    without a JSON. -> number of runs missing at the end (0 = complete)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = job_groups(d)
    stems = [rc.stem(a, s) for a, s in rc.run_stems(d)]
    threads = max(1, (os.cpu_count() or 1) // max(1, workers))
    stop = threading.Event()

    def counter():
        while not stop.wait(every_s):
            con.say(f"[runs] {finished(out_dir, stems)} of {len(stems)} finished")

    def worker(i: int) -> None:
        for conds, seeds in groups:
            mine = [rc.stem(c, s) for c in conds for s in seeds]
            if all((out_dir / f"{x}.json").exists() or (out_dir / f"{x}.claim").exists() for x in mine):
                continue
            cmd = [*base_cmd, "--conditions", *conds, "--seeds", *map(str, seeds), "--claim", "--no-collect",
                   "--worker-index", str(i), "--threads", str(threads)]
            code = runner(cmd, con)
            if code:
                con.say(f"[workers] worker {i}: train_grid exit code {code} on {conds} seeds {seeds}")

    th = threading.Thread(target=counter, daemon=True)
    th.start()
    for attempt in (1, 2):
        con.say(f"[workers] pass {attempt}: {remove_stale_claims(out_dir)} stale claims removed; "
                f"{finished(out_dir, stems)} of {len(stems)} runs already finished")
        ws = [threading.Thread(target=worker, args=(i,)) for i in range(workers)]
        for w in ws:
            w.start()
        for w in ws:
            w.join()
        if finished(out_dir, stems) == len(stems):
            break
    stop.set()
    missing = len(stems) - finished(out_dir, stems)
    con.say(f"[runs] {len(stems) - missing} of {len(stems)} finished")
    return missing


# ------------------------------------------------------------------------------------------- set-up checks

def mode_of(config: str) -> str:
    return "stage1" if Path(config).stem == rc.GRID_YAML["stage1"].stem else "look"


def check_design(mode: str, config: str, code_root: Path) -> dict:
    """The record in the code bundle equals the design recomputed from the bundle's roles and intake files, and the
    grid YAML / lists equal their recomputation (rep12_make_sets.check). -> the design."""
    import rep12_make_sets as ms

    d = rc.design(mode)
    rec = json.loads(rc.RECORD[mode].read_text(encoding="utf-8"))
    if rec != json.loads(json.dumps(d)):
        raise SystemExit(f"ERROR: {rc.RECORD[mode].name} differs from the design of the roles / intake files")
    if (code_root / config).resolve() != rc.GRID_YAML[mode].resolve():
        raise SystemExit(f"ERROR: --config {config} is not the design's grid {rc.GRID_YAML[mode]}")
    probs = ms.check(d)
    if probs:
        raise SystemExit("ERROR: " + "; ".join(probs[:5]))
    return d


def read_manifest(input_root: Path, name: str, ks) -> tuple[Path, list[dict]]:
    hits = ks.find_files(input_root, name)
    if len(hits) != 1:
        raise ks.SetupError(f"{len(hits)} {name} under {input_root}: attach exactly one dataset that holds it")
    with open(hits[0], newline="", encoding="utf-8") as f:
        return hits[0].parent, list(csv.DictReader(f))


def place(src: Path, rows: list[dict], lm_root: Path, only: set[str] | None = None, err=SystemExit) -> int:
    """Copy every role-'data' file (or only those whose rel_path is in `only`) from a flat dataset to
    <lm_root>/<rel_path> (never by bare name, never over an existing file)."""
    n = 0
    for r in rows:
        if r["role"] != "data" or (only is not None and r["rel_path"] not in only):
            continue
        if not (src / r["flat"]).is_file():
            raise err(f"{r['flat']} (for {r['rel_path']}) missing in {src}")
        dst = lm_root / r["rel_path"]
        if dst.exists():
            raise err(f"{r['rel_path']} already exists under {lm_root}: refusing to overwrite")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / r["flat"], dst)
        n += 1
    if only is not None and n != len(only):
        raise err(f"{len(only) - n} of the {len(only)} wanted files are not in the manifest at {src}")
    return n


def needed_files(d: dict) -> set[str]:
    need = {r["npz_path"] for t in d["test_sets"] for r in rc.test_rows_of(d, t)}
    need |= {rc.rel_npz(r["npz_path"]) for r in rc.dictionary_takes()}
    for a in d["arms"].values():
        if a["list"]:
            need |= {rc.rel_npz(r["npz_path"]) for r in rc.list_rows(a["list"])}
    return need


def verify_all(d: dict, rows: list[dict], lm_root: Path, sha=None, err=SystemExit) -> dict[str, int]:
    """Every manifest row's file is at <lm_root>/<rel_path> with its SHA-256; the manifest covers every list and test
    file and the 2-shot dictionary takes; every test set has exactly its clips present (no silently smaller test set,
    plan §11). -> clips per test set."""
    sha = sha or rc.file_sha256
    bad = [r["rel_path"] for r in rows if not (lm_root / r["rel_path"]).is_file() or sha(lm_root / r["rel_path"]) != r["sha256"]]
    if bad:
        raise err(f"{len(bad)} files missing or not as frozen (SHA-256): {bad[:5]}")
    listed = {r["rel_path"] for r in rows}
    need = needed_files(d)
    if need - listed:
        raise err(f"{len(need - listed)} list / test files are not in {MANIFEST}: {sorted(need - listed)[:5]}")
    counts = {}
    for t, ts in d["test_sets"].items():
        ps = [r["npz_path"] for r in rc.test_rows_of(d, t)]
        counts[t] = sum((lm_root / p).is_file() for p in ps)
        if counts[t] != ts["n"] or len(ps) != ts["n"]:
            raise err(f"test set {t}: {counts[t]} of {len(ps)} clips present, the plan says {ts['n']}")
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiments/rep12/rep12_grid.yaml", help="relative to the code root")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--input-root")
    ap.add_argument("--scratch")
    ap.add_argument("--out", help="results folder (default /kaggle/working/results)")
    ap.add_argument("--hard-stop-h", type=float, help="(informational) time the wrapper gives this step")
    ap.add_argument("--setup-only", action="store_true", help="prepare and verify the data, do not train")
    a = ap.parse_args(argv)
    from rumooz_ml import kaggle_setup as ks
    from scripts.paksign_kaggle_run import copy_listed
    from scripts.st_kaggle_run import grid_checkpoint

    t0 = time.time()
    code_src = HERE.parent
    mode = mode_of(a.config)
    d = check_design(mode, a.config, code_src)
    input_root = ks.kaggle_input_root(a.input_root)
    scratch = ks.scratch_root(a.scratch)
    out = Path(a.out) if a.out else ks.kaggle_working_root(None) / "results"
    print(f"mode {mode} | K {d['K']} | runs {len(rc.run_stems(d))} | test sets {list(d['test_sets'])} | input "
          f"{input_root} | out {out} | step budget {a.hard_stop_h} h", flush=True)
    try:
        ckpt = grid_checkpoint(code_src / a.config)
        lm_root = ks.prepare_landmarks(input_root, scratch / "landmarks")
        ck_root = ks.prepare_checkpoints(scratch / "models" / "openhands", names=["include_stgcn"],
                                         attached_roots=ks.find_attached_checkpoints(input_root))
        if ks.install_own_checkpoint(input_root, ck_root, ckpt) is None:
            raise ks.SetupError(f"checkpoint {ckpt}.ckpt not found under {input_root}")
        if mode == "look":
            hits = ks.find_files(input_root, PAK_MARKER)
            if len(hits) != 1:
                raise ks.SetupError(f"{len(hits)} {PAK_MARKER} under {input_root}: attach exactly one rumooz-paksign-data")
            for t, sub in (("paksign", "paksign"), ("hassan", "hassan")):
                copy_listed(hits[0].parent, lm_root / sub, [Path(r["npz_path"]).name for r in rc.test_rows_of(d, t)], t)
        n_p205 = 0
        if "p205" in d["test_sets"]:
            rsrc, rrows = read_manifest(input_root, REP_MANIFEST, ks)
            n_p205 = place(rsrc, rrows, lm_root, {r["npz_path"] for r in rc.test_rows_of(d, "p205")}, ks.SetupError)
        src, rows = read_manifest(input_root, MANIFEST, ks)
        n = place(src, rows, lm_root, None, ks.SetupError)
        counts = verify_all(d, rows, lm_root, ks.sha256_file, ks.SetupError)
    except ks.SetupError as e:
        sys.exit(f"ERROR: {e}")
    print(f"checkpoint {ckpt}; {n_p205} person205 files and {n} repaired replication files placed; {len(rows)} files "
          f"verified by SHA-256; test clips {counts}", flush=True)
    if a.setup_only:
        return
    code = scratch / "rumooz_code" / "rumooz"
    shutil.copytree(code_src, code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    grid_out = out / Path(a.config).stem
    base = [sys.executable, "-u", str(code / "scripts" / "train_grid.py"), str(code / a.config), "--root", str(code),
            "--set", f"paths.landmarks_root={lm_root}", "--set", f"paths.models_root={ck_root}",
            "--set", f"paths.out_dir={grid_out}"]
    print(f"setup {time.time() - t0:.0f} s; base command: " + " ".join(base), flush=True)
    con = Console(out / SEALED_LOG)
    try:
        missing = run_grid(d, base, grid_out, con, a.workers)
        con.say(f"[console] {con.hidden} trainer lines hidden from the console (metrics, tables, other); all of them "
                f"are in {SEALED_LOG}, sealed until the scorer's gates pass")
    finally:
        con.close()
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
