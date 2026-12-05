r"""Stage Y (PSL_SENTENCE_PLAN.md, Addendum 41): the cut file, a data report, the code archive for Kaggle, a local copy
unpacked as the Kaggle driver unpacks it, and the Kaggle folders.

    .venv\Scripts\python -I scripts\psl_sent\y_pack.py --make-config     configs/psl_sent/y_cut.json (written once;
                                                                        refused if it exists and differs)
    .venv\Scripts\python -I scripts\psl_sent\y_pack.py --data-report     the training / test counts of every (cut, seed)
                                                                        (pack columns only, no points)
    .venv\Scripts\python -I scripts\psl_sent\y_pack.py                   kaggle_upload\psl_sent_y\psl_sent_y_code.bin
    .venv\Scripts\python -I scripts\psl_sent\y_pack.py --unpack-to <dir>  also: the archive unpacked into <dir> (empty)
                                                                        and checked against its manifest
    .venv\Scripts\python -I scripts\psl_sent\y_pack.py --kaggle-folders  also kaggle_upload\psl_sent_y\{dataset,
                                                                        kernel_y_cpu, kernel_y_gpu} (not uploaded)

The archive is a zip under the name .bin (Kaggle unpacks .zip files). It is SELF-CONTAINED (as stage X's): every file
of the frozen stage-K and stage-W code archives (FROZEN_ARCHIVES; each taken from the repo and refused unless byte for
byte the archive's copy) and the stage-Y files (Y_FILES). y_manifest.json lists the SHA-256 of every file (the driver
checks it). Fixed time stamps, so the same files give the same bytes. The dataset folder holds only the code archive:
the start model C1_ALL_seed0 (C1_ALL_seed0_model.bin) is already in the stage-W dataset rumooz-psl-sent-w-data, which
the kernels attach, and the driver finds it by its SHA-256.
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
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CODE_ARCHIVE = "kaggle_upload/psl_sent_y/psl_sent_y_code.bin"
FROZEN_ARCHIVES = ["kaggle_upload/psl_sent_k/psl_sent_k_code.bin", "kaggle_upload/psl_sent_w/psl_sent_w_code.bin"]
Y_FILES = ["rumooz_ml/psl_sent/y_data.py", "scripts/psl_sent/y_train_run.py", "scripts/psl_sent/y_run_grid.py",
           "scripts/psl_sent/y_score_runs.py", "scripts/psl_sent/y_kaggle_driver.py", "scripts/psl_sent/y_pack.py",
           "configs/psl_sent/y_cut.json"]
MANIFEST = "y_manifest.json"
NEEDED = ["rumooz_ml/__init__.py", "rumooz_ml/psl_sent/__init__.py", "rumooz_ml/psl_sent/k_data.py",
          "rumooz_ml/psl_sent/w_data.py", "rumooz_ml/psl_sent/d_data.py", "rumooz_ml/psl_sent/d_compose.py",
          "rumooz_ml/psl_sent/c_compose.py", "rumooz_ml/psl_sent/b_compose.py", "rumooz_ml/psl_sent/b_data.py",
          "rumooz_ml/psl_sent/pack.py", "rumooz_ml/psl_sent/features.py", "rumooz_ml/psl_sent/model.py",
          "rumooz_ml/psl_sent/compose.py", "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/b_run_grid.py",
          "scripts/psl_sent/k_train_run.py", "configs/psl_sent/d_signers.json", "configs/psl_sent/d_words.csv"]
EXTRA_PACK = "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"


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
    for arch in FROZEN_ARCHIVES:
        ap = ROOT / arch
        if not ap.exists():
            problems.append(f"{arch} missing")
            continue
        with zipfile.ZipFile(ap) as zf:
            for n in zf.namelist():
                if n.endswith("/"):
                    continue
                want = zf.read(n)
                rp = ROOT / n
                if not rp.exists():
                    problems.append(f"{n} (in {arch}) missing in the repo")
                    continue
                got = rp.read_bytes()
                if got != want:
                    problems.append(f"{n}: the repo's file differs from the one in {arch}")
                    continue
                if n in files and files[n] != got:
                    problems.append(f"{n}: two frozen archives hold different versions")
                    continue
                files[n] = got
                origin.setdefault(n, arch)
    for n in Y_FILES:
        rp = ROOT / n
        if not rp.exists():
            problems.append(f"{n} missing")
            continue
        if n in files:
            problems.append(f"{n} is also in a frozen archive")
            continue
        files[n] = rp.read_bytes()
        origin[n] = "stage Y (new)"
    missing = [n for n in NEEDED if n not in files]
    if missing:
        problems.append(f"needed files not collected: {missing}")
    return files, origin, problems


def build(out: Path) -> int:
    files, origin, problems = collect()
    if problems:
        print("REFUSED: " + "; ".join(problems))
        return 2
    manifest = {"plan": "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 41", "made_by": "scripts/psl_sent/y_pack.py",
                "frozen_archives": {a: sha256(ROOT / a) for a in FROZEN_ARCHIVES},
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
    for n in Y_FILES:
        print(f"  {n}  {manifest['files'][n]}")
    print(f"  frozen files: {sum(1 for v in origin.values() if v != 'stage Y (new)')} (each equal to its archive's copy)")
    return 0


def unpack(archive: Path, dest: Path) -> int:
    """As y_kaggle_driver.py: unpack the archive and check every file against the manifest."""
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
    missing = [p for p in NEEDED + Y_FILES if not (dest / p).is_file()]
    if missing:
        print(f"REFUSED: files missing after unpacking: {missing}")
        return 2
    print(f"unpacked {len(names)} files -> {dest}; manifest checked")
    return 0


# ------------------------------------------------------------------ the cut file and the data report
def inputs():
    from rumooz_ml.psl_sent.w_data import check_w34_inputs
    cfg = ROOT / "configs/psl_sent"
    signers, rows, problems = check_w34_inputs(ROOT / EXTRA_PACK, cfg / "d_signers.json", cfg / "d_words.csv")
    return signers, rows, problems


def make_config() -> int:
    from rumooz_ml.psl_sent.y_data import Y_CUT, check_cut, cut_doc_from, same_doc
    signers, rows, problems = inputs()
    if problems:
        print("REFUSED:", problems)
        return 2
    doc = cut_doc_from(ROOT / EXTRA_PACK, ROOT / "configs/psl_sent/d_signers.json", signers, rows)
    bad = check_cut(doc)
    if bad:
        print("REFUSED: " + "; ".join(bad))
        return 2
    p = ROOT / Y_CUT
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        if not same_doc(old, doc):
            print(f"REFUSED: {p} exists and differs from what y_data.cut_doc gives")
            return 2
        print(f"{p} unchanged")
    else:
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {p}")
    print("half A:", doc["half_A"])
    print("half B:", doc["half_B"])
    print("kept (all clips in every arm):", doc["kept_words"])
    return 0


def data_report() -> int:
    """Per (cut, seed): training clips, poor / rich words, test clips on poor and rich words, signers with a rich-word
    clip (the donors that can have statistics); from the pack columns and y_cut.json (no points)."""
    from rumooz_ml.psl_sent.y_data import CUTS, SEEDS, Y_CUT, check_cut, check_tests_apart, plan_counts, read_json_file, y_plan
    signers, rows, problems = inputs()
    if problems:
        print("REFUSED:", problems)
        return 2
    doc = read_json_file(ROOT / Y_CUT)
    bad = check_cut(doc)
    if bad:
        print("REFUSED: " + "; ".join(bad))
        return 2
    pw = doc["training_signers_per_word"]
    print(f"words {len(doc['words'])}; eligible {len(doc['eligible_words'])} (8..12 training signers); kept "
          f"{doc['kept_words']} with {[len(pw[w]) for w in doc['kept_words']]} training signer(s)")
    print(f"half A ({len(doc['half_A'])}): {doc['half_A']}\nhalf B ({len(doc['half_B'])}): {doc['half_B']}")
    print("\n(cut, seed) | training clips base-like / real2 (poor + rich + j,z) | poor / rich words | test clips "
          "poor / rich / other (words) | signers with a rich-word clip | donors with statistics (>= 3 rich words; "
          "left out: rich words) | one signers without statistics | one signers (distinct)")
    for cut in CUTS:
        for s in SEEDS:
            pb = y_plan(doc, rows, "base", cut, s)
            p2 = y_plan(doc, rows, "real2", cut, s)
            check_tests_apart(pb["train_ids"], pb["test_ids"])
            check_tests_apart(p2["train_ids"], p2["test_ids"])
            cb, c2 = plan_counts(pb), plan_counts(p2)
            tc, tw = cb["test_clips"], cb["test_words"]
            print(f"  {cut} s{s} | {cb['training_clips']} ({cb['training_clips_poor']} + {cb['training_clips_rich']} + "
                  f"{cb['training_clips_other']}) / {c2['training_clips']} ({c2['training_clips_poor']} + "
                  f"{c2['training_clips_rich']} + {c2['training_clips_other']}) | {cb['poor_words']} / {cb['rich_words']} | "
                  f"{tc['poor']} ({tw['poor']}) / {tc['rich']} ({tw['rich']}) / {tc['other']} ({tw['other']}) | "
                  f"{cb['signers_with_rich_clips']} | {cb['signers_with_statistics']} ({cb['left_out_of_statistics']}) | "
                  f"{cb['one_signers_without_statistics']} | "
                  f"{len(set(pb['one_signer'].values()))}")
    return 0


# ------------------------------------------------------------------ the Kaggle folders
KAGGLE_USER = "alifsayali"
Y_DATASET = "rumooz-psl-sent-y-data"
SOURCES = ["rumooz-psl-sent-b-data", "rumooz-psl-sent-k-data", "rumooz-psl-sent-l-code", "rumooz-psl-sent-w-data",
           Y_DATASET]
REHEARSAL_LINE = "REHEARSAL = False                           # True: the short CPU rehearsal; False: the runs of RUNS on GPU"


def kaggle_folders(archive: Path) -> int:
    """kaggle_upload/psl_sent_y/{dataset, kernel_y_cpu, kernel_y_gpu}. Nothing is uploaded here."""
    base = ROOT / "kaggle_upload" / "psl_sent_y"
    ds = base / "dataset"
    drv = (HERE / "y_kaggle_driver.py").read_text(encoding="utf-8")
    if drv.count(REHEARSAL_LINE) != 1:
        print("REFUSED: the REHEARSAL line of y_kaggle_driver.py is not where y_pack.py expects it")
        return 2
    ds.mkdir(parents=True, exist_ok=True)
    (ds / archive.name).write_bytes(archive.read_bytes())
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": Y_DATASET, "id": f"{KAGGLE_USER}/{Y_DATASET}", "licenses": [{"name": "other"}]},
        indent=2) + "\n", encoding="utf-8")
    for rehearsal, name, gpu in ((True, "rumooz-psl-sent-y-cpu", False), (False, "rumooz-psl-sent-y", True)):
        kd = base / ("kernel_y_gpu" if gpu else "kernel_y_cpu")
        kd.mkdir(parents=True, exist_ok=True)
        line = REHEARSAL_LINE.replace("REHEARSAL = False", f"REHEARSAL = {rehearsal}", 1)
        (kd / "driver.py").write_text(drv.replace(REHEARSAL_LINE, line), encoding="utf-8", newline="\n")
        meta = {"id": f"{KAGGLE_USER}/{name}", "title": name, "code_file": "driver.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": False,
                "dataset_sources": [f"{KAGGLE_USER}/{s}" for s in SOURCES],
                "competition_sources": [], "kernel_sources": []}
        (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        print(f"kernel folder {kd} (REHEARSAL {rehearsal}, GPU {gpu}); driver sha256 {sha256(kd / 'driver.py')}")
    print(f"dataset folder {ds}: {sorted(p.name for p in ds.iterdir())}; archive sha256 {sha256(ds / archive.name)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / CODE_ARCHIVE))
    ap.add_argument("--make-config", action="store_true", help="write configs/psl_sent/y_cut.json (once)")
    ap.add_argument("--data-report", action="store_true", help="print the counts of every (cut, seed) and stop")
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
