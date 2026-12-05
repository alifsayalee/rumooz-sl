r"""Stage X (PSL_SENTENCE_PLAN.md, Addendum 37): the halves file, a data report, the code archive for Kaggle, a local
copy unpacked as the Kaggle driver unpacks it, and the Kaggle folders.

    .venv\Scripts\python -I scripts\psl_sent\x_pack.py --make-config     configs/psl_sent/x_halves.json (written once;
                                                                        refused if it exists and differs)
    .venv\Scripts\python -I scripts\psl_sent\x_pack.py --data-report     the training / test counts of every run
                                                                        (pack columns only, no points)
    .venv\Scripts\python -I scripts\psl_sent\x_pack.py                   kaggle_upload\psl_sent_x\psl_sent_x_code.bin
    .venv\Scripts\python -I scripts\psl_sent\x_pack.py --unpack-to <dir>  also: the archive unpacked into <dir> (empty)
                                                                        and checked against its manifest
    .venv\Scripts\python -I scripts\psl_sent\x_pack.py --kaggle-folders  also kaggle_upload\psl_sent_x\{dataset,
                                                                        kernel_x_cpu, kernel_x_gpu} (not uploaded)

The archive is a zip under the name .bin (Kaggle unpacks .zip files). It is SELF-CONTAINED: every file of the frozen
stage-K and stage-W code archives (FROZEN_ARCHIVES), the stage-D configs the run checks (B_FILES, taken from the stage-B
/ D code archive psl_sent_b_code.bin) and the stage-X files (X_FILES). Every frozen file is taken from the repo and must
be byte for byte the file of its archive (else the build is refused). x_manifest.json lists the SHA-256 of every file
(the driver checks it). Fixed time stamps, so the same files give the same bytes. The dataset folder also gets a COPY of
P0_pre's model.pt named P0_pre_model.bin (SHA-256 checked; .bin so that Kaggle does not unpack it).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

CODE_ARCHIVE = "kaggle_upload/psl_sent_x/psl_sent_x_code.bin"
FROZEN_ARCHIVES = ["kaggle_upload/psl_sent_k/psl_sent_k_code.bin", "kaggle_upload/psl_sent_w/psl_sent_w_code.bin"]
B_ARCHIVE = "kaggle_upload/psl_sent_b/dataset/psl_sent_b_code.bin"
B_FILES = ["configs/psl_sent/b_folds/b_sets.json", "configs/psl_sent/b_folds/b_test2.json",
           "configs/psl_sent/b_folds/b_test5.json", "configs/psl_sent/cslr_glosses.csv", "configs/psl_sent/b_vocab.json",
           "configs/psl_sent/d_vocab.json"]
X_FILES = ["rumooz_ml/psl_sent/x_data.py", "scripts/psl_sent/x_train_run.py", "scripts/psl_sent/x_run_grid.py",
           "scripts/psl_sent/x_score_runs.py", "scripts/psl_sent/x_kaggle_driver.py", "scripts/psl_sent/x_pack.py",
           "configs/psl_sent/x_halves.json"]
MANIFEST = "x_manifest.json"
NEEDED = ["rumooz_ml/psl_sent/k_data.py", "rumooz_ml/psl_sent/w_data.py", "rumooz_ml/psl_sent/d_data.py",
          "rumooz_ml/psl_sent/d_compose.py", "rumooz_ml/psl_sent/c_compose.py", "rumooz_ml/psl_sent/b_data.py",
          "rumooz_ml/psl_sent/b_labels.py", "rumooz_ml/psl_sent/pack.py", "rumooz_ml/psl_sent/features.py",
          "rumooz_ml/psl_sent/model.py", "rumooz_ml/psl_sent/compose.py", "scripts/psl_sent/b_train_run.py",
          "scripts/psl_sent/b_run_grid.py", "scripts/psl_sent/k_train_run.py", "configs/psl_sent/k_splits.json",
          "configs/psl_sent/d_signers.json", "configs/psl_sent/d_words.csv"] + B_FILES
P0_MODEL_NAME = "P0_pre_model.bin"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def collect() -> tuple[dict, dict, list[str]]:
    """-> (path -> bytes, path -> where it comes from, problems)."""
    files, origin, problems = {}, {}, []

    def take(n: str, want: bytes, arch: str):
        rp = ROOT / n
        if not rp.exists():
            problems.append(f"{n} (in {arch}) missing in the repo")
            return
        got = rp.read_bytes()
        if got != want:
            problems.append(f"{n}: the repo's file differs from the one in {arch}")
            return
        if n in files and files[n] != got:
            problems.append(f"{n}: two frozen archives hold different versions")
            return
        files[n] = got
        origin.setdefault(n, arch)

    for arch in FROZEN_ARCHIVES:
        ap = ROOT / arch
        if not ap.exists():
            problems.append(f"{arch} missing")
            continue
        with zipfile.ZipFile(ap) as zf:
            for n in zf.namelist():
                if not n.endswith("/"):
                    take(n, zf.read(n), arch)
    bp = ROOT / B_ARCHIVE
    if not bp.exists():
        problems.append(f"{B_ARCHIVE} missing")
    else:
        with zipfile.ZipFile(bp) as zf:
            have = set(zf.namelist())
            for n in B_FILES:
                if n not in have:
                    problems.append(f"{n} is not in {B_ARCHIVE}")
                    continue
                take(n, zf.read(n), B_ARCHIVE)
    for n in X_FILES:
        rp = ROOT / n
        if not rp.exists():
            problems.append(f"{n} missing")
            continue
        if n in files:
            problems.append(f"{n} is also in a frozen archive")
            continue
        files[n] = rp.read_bytes()
        origin[n] = "stage X (new)"
    missing = [n for n in NEEDED if n not in files]
    if missing:
        problems.append(f"needed files not collected: {missing}")
    return files, origin, problems


def build(out: Path) -> int:
    files, origin, problems = collect()
    if problems:
        print("REFUSED: " + "; ".join(problems))
        return 2
    manifest = {"plan": "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 37", "made_by": "scripts/psl_sent/x_pack.py",
                "frozen_archives": {a: sha256(ROOT / a) for a in FROZEN_ARCHIVES + [B_ARCHIVE]},
                "files": {n: sha256_bytes(b) for n, b in sorted(files.items())},
                "origin": dict(sorted(origin.items()))}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for n, b in sorted(files.items()) + [(MANIFEST, (json.dumps(manifest, indent=1) + "\n").encode("utf-8"))]:
            zi = zipfile.ZipInfo(n, date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, b)
    tmp.replace(out)
    print(f"code archive {out}: {len(files)} files + {MANIFEST}, {out.stat().st_size / 1e3:.1f} kB, sha256 {sha256(out)}")
    for n in X_FILES:
        print(f"  {n}  {manifest['files'][n]}")
    print(f"  frozen files: {sum(1 for v in origin.values() if v != 'stage X (new)')} (each equal to its archive's copy)")
    return 0


def unpack(archive: Path, dest: Path) -> int:
    """As x_kaggle_driver.py: unpack the archive and check every file against the manifest."""
    if dest.exists() and any(dest.iterdir()):
        print(f"REFUSED: {dest} is not empty")
        return 2
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest)
        names = sorted(n for n in zf.namelist() if not n.endswith("/"))
    man = json.loads((dest / MANIFEST).read_text(encoding="utf-8"))
    bad = [p for p, h in man["files"].items() if not (dest / p).is_file() or sha256(dest / p) != h]
    extra = sorted(set(names) - set(man["files"]) - {MANIFEST})
    if bad or extra:
        print(f"REFUSED: the archive does not match its manifest: {bad} {extra}")
        return 2
    missing = [p for p in NEEDED + X_FILES if not (dest / p).is_file()]
    if missing:
        print(f"REFUSED: files missing after unpacking: {missing}")
        return 2
    print(f"unpacked {len(names)} files -> {dest}; manifest checked")
    return 0


# ------------------------------------------------------------------ the halves file and the data report
def make_config() -> int:
    from rumooz_ml.psl_sent.x_data import X_HALVES, check_halves, halves_doc_from, same_doc
    doc = halves_doc_from(ROOT / "configs/psl_sent/k_splits.json", ROOT / "configs/psl_sent/d_vocab.json")
    bad = check_halves(doc)
    if bad:
        print("REFUSED: " + "; ".join(bad))
        return 2
    p = ROOT / X_HALVES
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        if not same_doc(old, doc):
            print(f"REFUSED: {p} exists and differs from what x_data.halves_doc gives")
            return 2
        print(f"{p} unchanged")
    else:
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {p}")
    print("half A:", doc["A"])
    print("half B:", doc["B"])
    return 0


def data_report() -> int:
    """The counts of every run from the pack columns and configs (no points), with stage D's guard."""
    from rumooz_ml.psl_sent.b_data import forbidden_for_run, pack_columns, read_cslr, read_folds
    from rumooz_ml.psl_sent.c_compose import ALL as C_ALL, sets_with_all
    from rumooz_ml.psl_sent.d_data import extra_forbidden
    from rumooz_ml.psl_sent.w_data import check_w34_inputs
    from rumooz_ml.psl_sent.x_data import (ALL, HFAD3, HFAD_SIGNERS, X2_FOLDS, HALVES, own_word_clips, people_bin,
                                           read_json_file, x1_plan, x1_tests, x2_plan, x2_tests, X_HALVES)
    cfg = ROOT / "configs/psl_sent"
    tokens = json.loads((cfg / "d_vocab.json").read_text(encoding="utf-8"))["tokens"]
    signers, wrows, problems = check_w34_inputs(ROOT / "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz",
                                                cfg / "d_signers.json", cfg / "d_words.csv")
    if problems:
        print("REFUSED:", problems)
        return 2
    erows = [{k: v for k, v in r.items() if k not in ("word", "person")} for r in wrows]
    sets, t2, t5 = read_folds(cfg / "b_folds")
    sets = sets_with_all(sets, {n: s.tokens for n, s in read_cslr(ROOT).items()})
    bcols = pack_columns(ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz")
    d_why = forbidden_for_run(bcols, "B1", C_ALL, sets, t2, t5)
    ewhy = extra_forbidden(erows, signers)
    own = own_word_clips(bcols, erows, d_why, ewhy, tokens)
    sp = read_json_file(cfg / "k_splits.json")
    src = {}
    for r in own:
        src[r["source"]] = src.get(r["source"], 0) + 1
    print(f"D1_ALL's single-sign clips: {len(own)} ({src}); words with a clip {len({r['token'] for r in own})}; "
          f"stage-D guard of the stage-B pack {len(d_why)} clips, of the extra pack {len(ewhy)} clips")
    print("\nX.1 | held out | training clips | words with a clip | training people | held-out test clips | "
          "test words | test words with 0 / 1 / 2 / 3+ training people | stage-B guard | other tests")
    for held in (ALL, HFAD3) + HFAD_SIGNERS:
        p = x1_plan(own, bcols, d_why, ewhy, held)
        t = x1_tests(bcols, erows, signers, t5, sp, tokens, held)
        hk = [it["ref"] for it in t.get("heldout", [])]
        ws = set(hk)
        bins = {lab: sum(1 for w in ws if people_bin(p["people"].get(w, 0)) == lab) for lab in ("0", "1", "2", "3+")}
        nppl = len({(r["source"], r["person"]) for r in p["train"]})
        others = {k: len(v) for k, v in t.items() if k != "heldout"}
        print(f"  {held:<9} | {len(p['train'])} | {len({r['token'] for r in p['train']})} | {nppl} | {len(hk)} | "
              f"{len(ws)} | {bins['0']} / {bins['1']} / {bins['2']} / {bins['3+']} | {len(p['forbidden_points'])} | "
              f"{others}")
        if held != ALL:
            cb = {lab: sum(1 for w in hk if people_bin(p["people"].get(w, 0)) == lab) for lab in ("0", "1", "2", "3+")}
            print(f"            held-out test CLIPS by training people 0 / 1 / 2 / 3+: {cb['0']} / {cb['1']} / "
                  f"{cb['2']} / {cb['3+']}")
    doc = read_json_file(ROOT / X_HALVES)
    print(f"\nX.2 halves (seed {doc['seed']}): A = {doc['A']}\n                   B = {doc['B']}")
    print("X.2 | run | PakSign training clips (words, signers) | T1 | T2 | T3 | W34 | PakSign guard")
    for fold in X2_FOLDS:
        for half in HALVES:
            p = x2_plan(own, sp, doc, fold, half)
            t = x2_tests(sp, erows, signers, doc, fold, half)
            sg = sorted({sp["clips"][k]["signer"] for k in p["pak_train"]})
            print(f"  {fold} {half} | {len(p['pak_train'])} ({len(set(p['pak_target'].values()))} words, {sg}) | "
                  f"{len(t['T1'])} | {len(t['T2'])} | {len(t['T3'])} | {len(t['w34_test'])} | "
                  f"{len(p['forbidden_paksign'])}")
    return 0


# ------------------------------------------------------------------ the Kaggle folders
KAGGLE_USER = "alifsayali"
X_DATASET = "rumooz-psl-sent-x-data"
SOURCES = ["rumooz-psl-sent-b-data", "rumooz-psl-sent-k-data", X_DATASET]
REHEARSAL_LINE = "REHEARSAL = False                           # True: the short CPU rehearsal; False: the runs of RUNS on GPU"


def kaggle_folders(archive: Path) -> int:
    """kaggle_upload/psl_sent_x/{dataset, kernel_x_cpu, kernel_x_gpu}. Nothing is uploaded here."""
    from rumooz_ml.psl_sent.x_data import P0_MODEL, P0_MODEL_SHA256
    base = ROOT / "kaggle_upload" / "psl_sent_x"
    ds = base / "dataset"
    p0 = ROOT / P0_MODEL
    if not p0.exists() or sha256(p0) != P0_MODEL_SHA256:
        print(f"REFUSED: {p0} missing or not P0_pre's model (SHA-256)")
        return 2
    drv = (HERE / "x_kaggle_driver.py").read_text(encoding="utf-8")
    if drv.count(REHEARSAL_LINE) != 1:
        print("REFUSED: the REHEARSAL line of x_kaggle_driver.py is not where x_pack.py expects it")
        return 2
    ds.mkdir(parents=True, exist_ok=True)
    (ds / archive.name).write_bytes(archive.read_bytes())
    target = ds / P0_MODEL_NAME
    if not (target.exists() and sha256(target) == P0_MODEL_SHA256):
        target.write_bytes(p0.read_bytes())
    if sha256(target) != P0_MODEL_SHA256:
        print(f"REFUSED: the copy {target} has another SHA-256")
        return 2
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": X_DATASET, "id": f"{KAGGLE_USER}/{X_DATASET}", "licenses": [{"name": "other"}]},
        indent=2) + "\n", encoding="utf-8")
    for rehearsal, name, gpu in ((True, "rumooz-psl-sent-x-cpu", False), (False, "rumooz-psl-sent-x", True)):
        kd = base / ("kernel_x_gpu" if gpu else "kernel_x_cpu")
        kd.mkdir(parents=True, exist_ok=True)
        line = REHEARSAL_LINE.replace("REHEARSAL = False", f"REHEARSAL = {rehearsal}", 1)
        (kd / "driver.py").write_text(drv.replace(REHEARSAL_LINE, line), encoding="utf-8", newline="\n")
        meta = {"id": f"{KAGGLE_USER}/{name}", "title": name, "code_file": "driver.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": False,
                "dataset_sources": [f"{KAGGLE_USER}/{s}" for s in SOURCES],
                "competition_sources": [], "kernel_sources": []}
        (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        print(f"kernel folder {kd} (REHEARSAL {rehearsal}, GPU {gpu}); driver sha256 {sha256(kd / 'driver.py')}")
    print(f"dataset folder {ds}: {sorted(p.name for p in ds.iterdir())}; {P0_MODEL_NAME} sha256 {sha256(target)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / CODE_ARCHIVE))
    ap.add_argument("--make-config", action="store_true", help="write configs/psl_sent/x_halves.json (once)")
    ap.add_argument("--data-report", action="store_true", help="print the counts of every run and stop")
    ap.add_argument("--unpack-to", default=None)
    ap.add_argument("--kaggle-folders", action="store_true", help="also the dataset and kernel folders for upload")
    a = ap.parse_args(argv)
    if a.make_config:
        return make_config()
    if a.data_report:
        return data_report()
    rc = build(Path(a.out))
    if rc:
        return rc
    if a.kaggle_folders:
        rc = kaggle_folders(Path(a.out))
        if rc:
            return rc
    if not a.unpack_to:
        return 0
    return unpack(Path(a.out), Path(a.unpack_to))


if __name__ == "__main__":
    sys.exit(main())
