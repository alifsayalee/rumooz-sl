r"""Stage Y2 (PSL_SENTENCE_PLAN.md, Addendum 49): a data report, the code archive for Kaggle, a local copy unpacked as the
Kaggle driver unpacks it, and the Kaggle folders.

    .venv\Scripts\python -I scripts\psl_sent\y2_pack.py --data-report     Y2.1: the clips of every (cut, seed) (stage Y's
                                                                         base clips); Y2.2: poor / rich words, signers
                                                                         with statistics (pack columns only, no points)
    .venv\Scripts\python -I scripts\psl_sent\y2_pack.py                   kaggle_upload\psl_sent_y2\psl_sent_y2_code.bin
    .venv\Scripts\python -I scripts\psl_sent\y2_pack.py --unpack-to <dir>  also: the archive unpacked into <dir> (empty)
                                                                         and checked against its manifest
    .venv\Scripts\python -I scripts\psl_sent\y2_pack.py --kaggle-folders  also kaggle_upload\psl_sent_y2\{dataset,
                                                                         kernel_y2_cpu, kernel_y2a_gpu, kernel_y2b_gpu}
                                                                         (not uploaded)

The archive is a zip under the name .bin (Kaggle unpacks .zip files). It is SELF-CONTAINED: every file of the frozen
stage-Y and stage-X code archives (FROZEN_ARCHIVES, each checked against its SHA-256 of Addenda 42 and 38; every file
taken from the repo and refused unless byte for byte the archive's copy; their own manifests y_manifest.json /
x_manifest.json are not copied) and the stage-Y2 files (Y2_FILES). y2_manifest.json lists the SHA-256 of every file
(the driver checks it). Fixed time stamps, so the same files give the same bytes. The dataset folder holds only the code
archive: C1_ALL_seed0 is in rumooz-psl-sent-w-data and P0_pre in rumooz-psl-sent-x-data (the kernels attach them; the
driver finds them by SHA-256).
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

CODE_ARCHIVE = "kaggle_upload/psl_sent_y2/psl_sent_y2_code.bin"
FROZEN_ARCHIVES = {"kaggle_upload/psl_sent_y/psl_sent_y_code.bin":
                   "2771208f124a3ab81caebecae9fd601e16fb2466242fb92d68e8fe6ec9243c6d",       # Addendum 42
                   "kaggle_upload/psl_sent_x/psl_sent_x_code.bin":
                   "639ca2cbd6b25bb7311fd6b6e8978716fce6bc99f794f19b8250642f80d2ba8c"}       # Addendum 38
SKIP_FROM_FROZEN = {"y_manifest.json", "x_manifest.json"}
Y2_FILES = ["rumooz_ml/psl_sent/y2_data.py", "scripts/psl_sent/y2_train_run.py", "scripts/psl_sent/y2_run_grid.py",
            "scripts/psl_sent/y2_score_runs.py", "scripts/psl_sent/y2_kaggle_driver.py", "scripts/psl_sent/y2_pack.py"]
MANIFEST = "y2_manifest.json"
NEEDED = ["rumooz_ml/__init__.py", "rumooz_ml/psl_sent/__init__.py", "rumooz_ml/psl_sent/y_data.py",
          "rumooz_ml/psl_sent/x_data.py", "rumooz_ml/psl_sent/k_data.py", "rumooz_ml/psl_sent/w_data.py",
          "rumooz_ml/psl_sent/d_data.py", "rumooz_ml/psl_sent/d_compose.py", "rumooz_ml/psl_sent/c_compose.py",
          "rumooz_ml/psl_sent/b_compose.py", "rumooz_ml/psl_sent/b_data.py", "rumooz_ml/psl_sent/b_labels.py",
          "rumooz_ml/psl_sent/pack.py", "rumooz_ml/psl_sent/features.py", "rumooz_ml/psl_sent/model.py",
          "rumooz_ml/psl_sent/compose.py", "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/b_run_grid.py",
          "scripts/psl_sent/k_train_run.py", "scripts/psl_sent/y_train_run.py", "scripts/psl_sent/x_train_run.py",
          "configs/psl_sent/d_signers.json", "configs/psl_sent/d_words.csv", "configs/psl_sent/y_cut.json",
          "configs/psl_sent/k_splits.json", "configs/psl_sent/b_vocab.json", "configs/psl_sent/d_vocab.json",
          "configs/psl_sent/x_halves.json", "configs/psl_sent/cslr_glosses.csv", "configs/psl_sent/b_folds/b_sets.json",
          "configs/psl_sent/b_folds/b_test2.json", "configs/psl_sent/b_folds/b_test5.json"]
EXTRA_PACK = "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"
POINTS_PACK = "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"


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
    for arch, want_sha in FROZEN_ARCHIVES.items():
        ap = ROOT / arch
        if not ap.exists():
            problems.append(f"{arch} missing")
            continue
        if sha256(ap) != want_sha:
            problems.append(f"{arch} is not the frozen archive (SHA-256 differs)")
            continue
        with zipfile.ZipFile(ap) as zf:
            for n in zf.namelist():
                if n.endswith("/") or n in SKIP_FROM_FROZEN:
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
    for n in Y2_FILES:
        rp = ROOT / n
        if not rp.exists():
            problems.append(f"{n} missing")
            continue
        if n in files:
            problems.append(f"{n} is also in a frozen archive")
            continue
        files[n] = rp.read_bytes()
        origin[n] = "stage Y2 (new)"
    missing = [n for n in NEEDED if n not in files]
    if missing:
        problems.append(f"needed files not collected: {missing}")
    return files, origin, problems


def build(out: Path) -> int:
    files, origin, problems = collect()
    if problems:
        print("REFUSED: " + "; ".join(problems))
        return 2
    manifest = {"plan": "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 49", "made_by": "scripts/psl_sent/y2_pack.py",
                "frozen_archives": dict(FROZEN_ARCHIVES),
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
    print(f"code archive {out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else out.name}: {len(files)} "
          f"files + {MANIFEST}, {out.stat().st_size / 1e3:.1f} kB, sha256 {sha256(out)}")
    for n in Y2_FILES:
        print(f"  {n}  {manifest['files'][n]}")
    print(f"  frozen files: {sum(1 for v in origin.values() if v != 'stage Y2 (new)')} (each equal to its archive's copy)")
    return 0


def unpack(archive: Path, dest: Path) -> int:
    """As y2_kaggle_driver.py: unpack the archive and check every file against the manifest."""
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
    missing = [p for p in NEEDED + Y2_FILES if not (dest / p).is_file()]
    if missing:
        print(f"REFUSED: files missing after unpacking: {missing}")
        return 2
    print(f"unpacked {len(names)} files -> {dest}; manifest checked")
    return 0


# ------------------------------------------------------------------ the data report (pack columns, no points)
def y22_plan_from_columns() -> tuple[dict, dict]:
    """X1_p0_HFAD3's plan from the pack columns and configs, exactly as x_pack.data_report / x_train_run.read_inputs
    build it (stage D's guard). -> (plan, tests)."""
    from rumooz_ml.psl_sent.b_data import forbidden_for_run, pack_columns, read_cslr, read_folds
    from rumooz_ml.psl_sent.c_compose import ALL as C_ALL, sets_with_all
    from rumooz_ml.psl_sent.d_data import extra_forbidden
    from rumooz_ml.psl_sent.w_data import check_w34_inputs
    from rumooz_ml.psl_sent.x_data import own_word_clips, read_json_file, x1_plan, x1_tests
    from rumooz_ml.psl_sent.y2_data import Y22_HELD
    cfg = ROOT / "configs/psl_sent"
    tokens = json.loads((cfg / "d_vocab.json").read_text(encoding="utf-8"))["tokens"]
    signers, wrows, problems = check_w34_inputs(ROOT / EXTRA_PACK, cfg / "d_signers.json", cfg / "d_words.csv")
    if problems:
        raise SystemExit(f"REFUSED: {problems}")
    erows = [{k: v for k, v in r.items() if k not in ("word", "person")} for r in wrows]
    sets, t2, t5 = read_folds(cfg / "b_folds")
    sets = sets_with_all(sets, {n: s.tokens for n, s in read_cslr(ROOT).items()})
    bcols = pack_columns(ROOT / POINTS_PACK)
    d_why = forbidden_for_run(bcols, "B1", C_ALL, sets, t2, t5)
    ewhy = extra_forbidden(erows, signers)
    own = own_word_clips(bcols, erows, d_why, ewhy, tokens)
    sp = read_json_file(cfg / "k_splits.json")
    return x1_plan(own, bcols, d_why, ewhy, Y22_HELD), x1_tests(bcols, erows, signers, t5, sp, tokens, Y22_HELD)


def data_report() -> int:
    from rumooz_ml.psl_sent.w_data import check_w34_inputs
    from rumooz_ml.psl_sent.x_data import people_bin
    from rumooz_ml.psl_sent.y_data import CUTS, SEEDS, Y_CUT, check_cut, plan_counts, read_json_file, y_plan
    from rumooz_ml.psl_sent.y2_data import Y21_BASE_ARM, person_map, y22_counts, y22_words
    cfg = ROOT / "configs/psl_sent"
    signers, rows, problems = check_w34_inputs(ROOT / EXTRA_PACK, cfg / "d_signers.json", cfg / "d_words.csv")
    if problems:
        print("REFUSED:", problems)
        return 2
    doc = read_json_file(ROOT / Y_CUT)
    bad = check_cut(doc)
    if bad:
        print("REFUSED: " + "; ".join(bad))
        return 2
    print("Y2.1: every arm trains on stage Y's base / path clips of its (cut, seed)")
    print("(cut, seed) | training clips (poor + rich + j,z) | poor / rich words | test clips poor / rich | signers "
          "with statistics | one signers without statistics")
    for cut in CUTS:
        for s in SEEDS:
            c = plan_counts(y_plan(doc, rows, Y21_BASE_ARM, cut, s))
            print(f"  {cut} s{s} | {c['training_clips']} ({c['training_clips_poor']} + {c['training_clips_rich']} + "
                  f"{c['training_clips_other']}) | {c['poor_words']} / {c['rich_words']} | {c['test_clips']['poor']} / "
                  f"{c['test_clips']['rich']} | {c['signers_with_statistics']} | {c['one_signers_without_statistics']}")
    plan, tests = y22_plan_from_columns()
    person_map(plan)                                    # refuses a name shared by a W34 person and a stage-B signer
    c = y22_counts(plan)
    poor, rich = y22_words(plan["people"])
    src = {}
    for r in plan["train"]:
        src[r["source"]] = src.get(r["source"], 0) + 1
    print(f"\nY2.2 (= X1_p0_HFAD3's plan): training clips {c['training_clips']} {src} (X1_p0_HFAD3: 15276); words with "
          f"a clip {len(plan['people'])}")
    print(f"  poor words (exactly 1 training person): {c['poor_words']} ({c['poor_word_training_clips']} clips); "
          f"rich words (>= 8 people): {c['rich_words']} ({c['rich_word_training_clips']} clips)")
    print(f"  signers with a rich-word clip {c['signers_with_rich_clips']}; with statistics (>= {c['min_rich_words']} "
          f"rich words) {c['signers_with_statistics']}; left out {c['left_out_of_statistics']}")
    print(f"  dictionary signer ({c['dict_signer']}) has statistics: {c['dict_signer_has_statistics']} "
          f"(his rich words: {c['dict_signer_rich_words']})")
    print(f"  poor-word clips by signer: {c['poor_word_clips_by_signer']}")
    print(f"  poor-word clips of a signer without statistics: {c['poor_word_clips_signer_without_statistics']}; "
          f"poor words whose one signer has none: {c['poor_words_signer_without_statistics']}")
    print(f"  rich words: {rich}")
    print(f"  poor words that are W34 tokens: {[w for w in poor if any(r['token'] == w and r['source'] == 'w34' for r in plan['train'])]}")
    hk = [it for it in tests["heldout"]]
    one = [it for it in hk if plan["people"].get(it["ref"], 0) == 1]
    print(f"  held-out test: {len(hk)} clips; on words with 1 training person {len(one)} clips, "
          f"{len({it['ref'] for it in one})} words (X1_p0_HFAD3: 1,218 clips, 375 words); by bin "
          f"{ {lab: sum(1 for it in hk if people_bin(plan['people'].get(it['ref'], 0)) == lab) for lab in ('0', '1', '2', '3+')} }")
    return 0


# ------------------------------------------------------------------ the Kaggle folders
KAGGLE_USER = "alifsayali"
Y2_DATASET = "rumooz-psl-sent-y2-data"
SOURCES_Y21 = ["rumooz-psl-sent-b-data", "rumooz-psl-sent-k-data", "rumooz-psl-sent-l-code", "rumooz-psl-sent-w-data",
               Y2_DATASET]                                                     # as stage Y's GPU kernel
SOURCES_Y22 = ["rumooz-psl-sent-b-data", "rumooz-psl-sent-k-data", "rumooz-psl-sent-x-data", Y2_DATASET]   # as X's
SOURCES_CPU = ["rumooz-psl-sent-b-data", "rumooz-psl-sent-k-data", "rumooz-psl-sent-l-code", "rumooz-psl-sent-w-data",
               "rumooz-psl-sent-x-data", Y2_DATASET]
REHEARSAL_LINE = "REHEARSAL = False                           # True: the short CPU rehearsal; False: the runs of PART on GPU"
PART_LINE = "PART = None                                 # 'y21' or 'y22' (GPU kernels); None = both"
KERNELS = [  # folder, kernel name, REHEARSAL, PART, GPU, sources
    ("kernel_y2_cpu", "rumooz-psl-sent-y2-cpu", True, None, False, SOURCES_CPU),
    ("kernel_y2a_gpu", "rumooz-psl-sent-y2a", False, "y21", True, SOURCES_Y21),
    ("kernel_y2b_gpu", "rumooz-psl-sent-y2b", False, "y22", True, SOURCES_Y22),
]


def driver_text(drv: str, rehearsal: bool, part: str | None) -> str:
    line = REHEARSAL_LINE.replace("REHEARSAL = False", f"REHEARSAL = {rehearsal}", 1)
    pline = PART_LINE.replace("PART = None", f"PART = {part!r}", 1)
    return drv.replace(REHEARSAL_LINE, line).replace(PART_LINE, pline)


def kaggle_folders(archive: Path) -> int:
    """kaggle_upload/psl_sent_y2/{dataset, kernel_y2_cpu, kernel_y2a_gpu, kernel_y2b_gpu}. Nothing is uploaded here."""
    base = ROOT / "kaggle_upload" / "psl_sent_y2"
    ds = base / "dataset"
    drv = (HERE / "y2_kaggle_driver.py").read_text(encoding="utf-8")
    if drv.count(REHEARSAL_LINE) != 1 or drv.count(PART_LINE) != 1:
        print("REFUSED: the REHEARSAL / PART lines of y2_kaggle_driver.py are not where y2_pack.py expects them")
        return 2
    ds.mkdir(parents=True, exist_ok=True)
    (ds / archive.name).write_bytes(archive.read_bytes())
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": Y2_DATASET, "id": f"{KAGGLE_USER}/{Y2_DATASET}", "licenses": [{"name": "other"}]},
        indent=2) + "\n", encoding="utf-8")
    for folder, name, rehearsal, part, gpu, sources in KERNELS:
        kd = base / folder
        kd.mkdir(parents=True, exist_ok=True)
        (kd / "driver.py").write_text(driver_text(drv, rehearsal, part), encoding="utf-8", newline="\n")
        meta = {"id": f"{KAGGLE_USER}/{name}", "title": name, "code_file": "driver.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": False,
                "dataset_sources": [f"{KAGGLE_USER}/{s}" for s in sources],
                "competition_sources": [], "kernel_sources": []}
        (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        print(f"kernel folder kaggle_upload/psl_sent_y2/{folder} (REHEARSAL {rehearsal}, PART {part}, GPU {gpu}); "
              f"driver sha256 {sha256(kd / 'driver.py')}")
    print(f"dataset folder kaggle_upload/psl_sent_y2/dataset: {sorted(p.name for p in ds.iterdir())}; archive sha256 "
          f"{sha256(ds / archive.name)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / CODE_ARCHIVE))
    ap.add_argument("--data-report", action="store_true", help="print the counts of both parts and stop")
    ap.add_argument("--unpack-to", default=None)
    ap.add_argument("--kaggle-folders", action="store_true", help="also the dataset and kernel folders for upload")
    a = ap.parse_args(argv)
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
