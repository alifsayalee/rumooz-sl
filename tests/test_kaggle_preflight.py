"""scripts/kaggle_preflight.py: the code-bundle check that would have caught the 23 Nov LF slip (project log §34d).

No torch. The two real-data tests need the git-ignored code zip and the Kaggle landmark manifest of this machine and
are skipped elsewhere; they prove the check reproduces the reference run's data_hash 8f9ea3ffc3cc from the current
bundle and run 1's 57a32170c679 when configs/split_overrides.csv is packed with LF, and that it then fails naming
that file.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("kaggle_preflight", ROOT / "scripts" / "kaggle_preflight.py")
kp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kp)

ZIP = ROOT / "kaggle_upload" / "rep" / "code_alifsayali" / "rumooz-code-rep.zip"
GRID = "configs/experiments/rep/rep_grid.yaml"
REF = ROOT / "results" / "kaggle_alifsayali_rumooz-st-ft" / "results" / "st_grid" / "ctrl__shots-2__seed-0.json"
OVERRIDES = "configs/split_overrides.csv"
REF_HASH = "8f9ea3ffc3cc"     # the Spreadthesign reference run (and person205 run 2)
LF_HASH = "57a32170c679"      # person205 run 1: split_overrides.csv packed with LF

real = pytest.mark.skipif(not (ZIP.is_file() and kp.DEFAULT_MANIFEST.is_file() and REF.is_file()),
                          reason="needs the local code zip, Kaggle landmark manifest and reference run (git-ignored)")


def _rewrite(src: Path, dst: Path, changes: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zo:
        for n in zi.namelist():
            zo.writestr(n, changes.get(n, zi.read(n)))
    return dst


def _run(zip_path: Path, **kw) -> tuple[int, str]:
    lines = []
    rc = kp.run(zip_path, GRID, REF, None, kp.DEFAULT_MANIFEST, kp.DEFAULT_LANDMARKS, ROOT, out=lines.append, **kw)
    return rc, "\n".join(lines)


# ------------------------------------------------------------------------------------------- pure helpers

def test_eol_state_and_with_eol():
    assert kp.eol_state(b"a\r\nb\r\n") == "CRLF"
    assert kp.eol_state(b"a\nb\n") == "LF"
    assert kp.eol_state(b"a\r\nb\n") == "mixed"
    assert kp.eol_state(b"ab") == "none"
    assert kp.with_eol(b"a\nb\r\n", True) == b"a\r\nb\r\n"
    assert kp.with_eol(b"a\r\nb\r\n", False) == b"a\nb\n"


def test_data_hash_matches_train_grid_formula():
    import hashlib

    npz, sizes, files, sel = ["d/x.npz"], {"d/x.npz": 7}, [b"p\n", b"s\n"], {"dedupe_duplicate_takes": True}
    h = hashlib.sha1(b"x.npz:7;" + b"p\n" + b"s\n").hexdigest()[:12]
    assert kp.data_hash(npz, sizes, files, {}) == h
    assert kp.data_hash(npz, sizes, files, sel) == hashlib.sha1((h + json.dumps(sel, sort_keys=True)).encode()).hexdigest()[:12]
    assert kp.raw_to_rel("data/raw/hfad/pk-hfad-1_x.mp4") == "hfad/pk-hfad-1_x.npz"


# ------------------------------------------------------------------------------------------- the real bundle

@real
def test_current_zip_reproduces_reference_hash():
    info = kp.zip_data_hash(ZIP, GRID)
    assert info["hash"] == REF_HASH
    assert info["files"][OVERRIDES] == "CRLF"
    assert json.loads(REF.read_text(encoding="utf-8"))["data_hash"] == REF_HASH
    rc, text = _run(ZIP)
    assert rc == 0, text
    assert "PRE-FLIGHT PASSED" in text


@real
def test_lf_overrides_gives_run1_hash_and_fails_naming_the_file(tmp_path):
    with zipfile.ZipFile(ZIP) as z:
        lf = z.read(OVERRIDES).replace(b"\r\n", b"\n")
    assert len(lf) == 1975          # project log §34d: 1,975 bytes LF vs 2,002 CRLF
    bad = _rewrite(ZIP, tmp_path / "lf.zip", {OVERRIDES: lf})
    info = kp.zip_data_hash(bad, GRID)
    assert info["hash"] == LF_HASH
    assert info["files"][OVERRIDES] == "LF"
    rc, text = _run(bad, check_git=False)
    assert rc == 1
    assert "DATA HASH MISMATCH" in text and f"{OVERRIDES}: the zip has LF line endings, the reference run had CRLF" in text
    for other in ("configs/test_pairs_100.csv:", "configs/test_subsets.json:"):   # only the guilty file is named
        assert other + " the zip has" not in text


@real
def test_content_change_is_not_called_a_line_ending_problem(tmp_path):
    with zipfile.ZipFile(ZIP) as z:
        b = z.read(OVERRIDES)
    bad = _rewrite(ZIP, tmp_path / "content.zip", {OVERRIDES: b + b"x\r\n"})
    rc, text = _run(bad, check_git=False)
    assert rc == 1 and "NOT line endings" in text


@real
def test_dirty_or_unknown_commit_fails(tmp_path):
    dirty = _rewrite(ZIP, tmp_path / "dirty.zip", {"GIT_COMMIT": b"ea01575-dirty\n"})
    rc, text = _run(dirty)
    assert rc == 1 and "-dirty" in text
    unknown = _rewrite(ZIP, tmp_path / "unknown.zip", {"GIT_COMMIT": b"0000000\n"})
    rc, text = _run(unknown)
    assert rc == 1 and "is not a commit" in text


@real
def test_tracked_file_edited_after_commit_fails(tmp_path):
    if subprocess.run(["git", "cat-file", "-e", "ea01575^{commit}"], cwd=ROOT).returncode:
        pytest.skip("commit ea01575 not in this clone")
    with zipfile.ZipFile(ZIP) as z:
        if z.read("GIT_COMMIT").decode().strip() != "ea01575":
            pytest.skip("the local bundle was rebuilt from another commit")
        b = z.read("scripts/train_grid.py")
    bad = _rewrite(ZIP, tmp_path / "edited.zip", {"scripts/train_grid.py": b + b"# edited\n"})
    rc, text = _run(bad)
    assert rc == 1 and "scripts/train_grid.py: content in the zip differs from commit" in text
