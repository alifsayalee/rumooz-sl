"""Tests of the per-signer intake tools of the HFAD replication plan (scripts/rep12_common.py,
scripts/analysis/rep12_identity_face.py, rep12_same_sign.py, rep12_review_sheets.py, scripts/rep12_trim.py).
Synthetic data, plus person205 self-tests that are skipped when his converted files are absent. Nothing here writes
outside pytest's tmp_path. No model, no torch.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import rep12_common as rc  # noqa: E402

P205 = rc.REP_ROOT / "person205_front" / "manifest.csv"
HAS_P205 = P205.is_file()


# ------------------------------------------------------------------------------------------------ common

def test_role_u_matches_roles_csv():
    assert round(rc.role_u("person205"), 4) == 0.5292          # plan §3 / D1
    assert rc.rule_role("person205") == "TRAIN"
    roles = rc.read_roles()
    for code, r in roles.items():
        assert round(rc.role_u(code), 4) == float(r["u"]), code
        assert rc.rule_role(code) == r["rule_role"], code
    assert rc.role_of("person205") == "TEST"                    # D3 override


def test_role_of_refuses_unknown_person(tmp_path):
    p = tmp_path / "roles.csv"
    p.write_text("person_code,u,role,rule_role\nperson1,0.1,TEST,TEST\n", encoding="utf-8")
    assert rc.role_of("person1", p) == "TEST"
    with pytest.raises(SystemExit):
        rc.role_of("person2", p)


@pytest.mark.parametrize("code,angle", [("Person255", "front"), ("person", "front"), ("person25x", "front"),
                                        ("person255", "Front"), ("person255", "")])
def test_check_signer_refuses(code, angle):
    with pytest.raises(SystemExit):
        rc.check_signer(code, angle)


def test_paths_and_frozen_guard():
    assert rc.out_dir("person255", "front", make=False) == ROOT / "results/analysis_hfad_rep12/person255_front"
    assert rc.qc_dir("person255", "front", "trim", make=False) == ROOT / "data/qc/hfad_rep12/person255_front/trim"
    assert rc.select_csv("person255", "front") == ROOT / "configs/rep12_select_person255_front.csv"
    for bad in (ROOT / "configs/rep_select.csv", ROOT / "results/analysis_hfad_rep/identity/x.csv",
                ROOT / "data/qc/hfad_rep/identity/review/review_01.png", ROOT / "data/qc/hfad_rep/trim/trim_01.png"):
        with pytest.raises(SystemExit):
            rc.assert_writable(bad)
    rc.assert_writable(ROOT / "results/analysis_hfad_rep12/person255_front/x.csv")
    rc.assert_writable(ROOT / "data/qc/hfad_rep12/person255_front/review/x.png")


def test_converted_signers(tmp_path):
    (tmp_path / "person1_front").mkdir()
    (tmp_path / "person1_front" / "manifest.csv").write_text("file\n" + "a\n" * 788, encoding="utf-8")
    (tmp_path / "person2_front").mkdir()
    (tmp_path / "person2_front" / "manifest.csv").write_text("file\n" + "a\n" * 10, encoding="utf-8")   # partial
    (tmp_path / "person3_front").mkdir()                                                               # no manifest
    assert rc.converted_signers(tmp_path) == [("person1", "front")]


# ------------------------------------------------------------------------------------------------ identity

def _people_rows(seed=0):
    """Synthetic clip means: target T; B = T's face exactly (no noise); C and hassan clearly different faces."""
    import hfad_rep_identity_face_body as fb
    import rep12_identity_face as idf

    rng = np.random.default_rng(seed)
    base = {}
    for p in ("T", "C", "hassan"):
        base[p] = {d: rng.normal(size=(52, d)) for d in (2, 3)}
    base["B"] = base["T"]
    rows = []
    for p, n, noise in (("T", 8, 0.02), ("B", 8, 0.0), ("C", 8, 0.02), ("hassan", 8, 0.02)):
        for k in range(n):
            means = {}
            for s, d in fb.VARIANTS:
                X = base[p][d][[fb.SUBSETS["full"].index(i) for i in fb.SUBSETS[s]]]
                means[f"{s}{d}d"] = fb.normalise(X + noise * rng.normal(size=X.shape))
            rows.append({"ext": "tasks", "person": p, "dataset": p, "session": f"v{k % 2}" if p == "hassan" else "",
                         "clip": f"{p}{k}", "means": means})
    return idf, rows


def test_identity_criterion_on_synthetic_people():
    idf, rows = _people_rows()
    out, thr = idf.verdicts(rows, "T")
    v = {r["candidate"]: r["verdict_same_extractor"] for r in out}
    assert v["C"] == idf.DIFF and v["hassan"] == idf.DIFF
    assert v["B"] == idf.SAME
    assert set(thr) == {"full2d", "full3d", "upper2d", "upper3d", "inner2d", "inner3d"}
    assert all(r["full3d_rank"] == i + 1 for i, r in enumerate(out))


def test_identity_cannot_tell_when_no_gap():
    idf, rows = _people_rows(1)
    # a second exact copy of T: B and B2 tie at rank 1-2, so "same" (needs a gap) is impossible, "different" too
    rows += [dict(r, person="B2", dataset="B2", clip=r["clip"] + "x") for r in rows if r["person"] == "B"]
    out, _ = idf.verdicts(rows, "T")
    v = {r["candidate"]: r["verdict_same_extractor"] for r in out}
    assert v["B"] == idf.CANT and v["B2"] == idf.CANT and v["C"] == idf.DIFF


def test_identity_kind_and_consequence():
    import rep12_identity_face as idf
    assert [idf.kind_of(p) for p in ("hfad", "hassan", "dict:woman_A", "person205_front")] == \
        ["hfad", "hassan", "dictionary", "replication"]
    assert set(idf.CONSEQUENCE) == {"hfad", "hassan", "dictionary", "replication"}


# ------------------------------------------------------------------------------------------------ same-sign

def _flags(role_top=10, reviewed=None, flag="same"):
    words = [r["word_id"] for r in rc.pairs()]
    out = []
    for k, w in enumerate(words):
        rev = reviewed is not None and w in reviewed
        out.append({"word_id": w, "english_label": "x", "auto_distance": str(round(1 - k / 100, 3)),
                    "auto_rank": str(k + 1), "flag": flag if rev else "", "reviewed_by_eye": "yes" if rev else "no",
                    "note": ""})
    return words, out


def test_flags_check_train_needs_top10():
    import rep12_same_sign as ss
    words, fl = _flags(reviewed=None)
    with pytest.raises(SystemExit):
        ss.check_flags(fl, "TRAIN")
    words, fl = _flags(reviewed=set(_flags()[0][:10]))
    s = ss.check_flags(fl, "TRAIN")
    assert s["reviewed_by_eye"] == 10 and s["counts_reviewed"] == {"same": 10}
    with pytest.raises(SystemExit):
        ss.check_flags(fl, "TEST")                     # TEST: all 100 must be looked at
    words, fl = _flags(reviewed=set(_flags()[0]))
    s = ss.check_flags(fl, "TEST")
    assert s["clean_subset_size"] == 100


@pytest.mark.parametrize("mutate", ["missing", "unknown_word", "bad_flag", "flag_not_looked", "bad_reviewed"])
def test_flags_check_refuses(mutate):
    import rep12_same_sign as ss
    words, fl = _flags(reviewed=set(_flags()[0][:10]))
    if mutate == "missing":
        fl = fl[1:]
    elif mutate == "unknown_word":
        fl.append(dict(fl[0], word_id="999999"))
    elif mutate == "bad_flag":
        fl[0]["flag"] = "maybe"
    elif mutate == "flag_not_looked":
        fl[50]["flag"] = "same"
    else:
        fl[0]["reviewed_by_eye"] = "y"
    with pytest.raises(SystemExit):
        ss.check_flags(fl, "TRAIN")


def test_flags_template_columns_and_order():
    import rep12_same_sign as ss
    pairs = rc.pairs()
    rows = [{"word_id": r["word_id"], "english_label": r["english_label"], "auto_distance": 0.1 * k,
             "auto_rank": 100 - k} for k, r in enumerate(pairs)]
    t = ss.flags_template(rows[::-1])
    assert [r["word_id"] for r in t] == [r["word_id"] for r in pairs]
    assert list(t[0]) == rc.FLAG_FIELDS
    assert all(r["reviewed_by_eye"] == "no" and r["flag"] == "" for r in t)


def test_review_choose():
    import rep12_review_sheets as rs
    rows = [{"word_id": str(k), "auto_rank": str(k)} for k in range(1, 21)] + [{"word_id": "x", "auto_rank": ""}]
    got = rs.choose(rows, ["5", "x"], top=3, nearest=2, all_=False)
    assert got == [("1", "most distant"), ("2", "most distant"), ("3", "most distant"), ("20", "nearest"),
                   ("19", "nearest"), ("5", "named"), ("x", "named")]
    assert len(rs.choose(rows, None, 0, 0, True)) == 20


# ------------------------------------------------------------------------------------------------ trim

def _clip(path: Path, n_rest0: int, n_act: int, n_rest1: int, w=1080, h=1920, fps=30.0):
    """Synthetic upright clip: both hands found; right wrist low at rest, raised to the face while signing."""
    T = n_rest0 + n_act + n_rest1
    lm = np.full((T, 543, 3), np.nan, np.float32)
    lm[:, :33] = 0.5
    lm[:, 11, :2] = (0.6, 0.4)   # left shoulder (image right)
    lm[:, 12, :2] = (0.4, 0.4)
    lm[:, 13, :2] = (0.62, 0.5)
    lm[:, 14, :2] = (0.38, 0.5)
    lm[:, 15, :2] = (0.6, 0.62)
    lm[:, 16, :2] = (0.4, 0.62)
    act = slice(n_rest0, n_rest0 + n_act)
    lm[act, 16, :2] = (0.45, 0.30)
    lm[:, 33:54, :2] = lm[:, 15:16, :2]
    lm[:, 54:75, :2] = lm[:, 16:17, :2]
    meta = {"width": w, "height": h, "fps": fps}
    np.savez(path, lm=lm, meta=np.array(json.dumps(meta)))
    return path


def test_trim_cut_and_fallback(tmp_path):
    import rep12_trim as tr
    a = _clip(tmp_path / "a.npz", 30, 50, 30)
    b = _clip(tmp_path / "b.npz", 45, 10, 45)
    ref = tr.rest_pose([a, b])
    num, _ = tr.cut_one(a, ref)
    assert num["method"] == "rest" and abs(num["start_frame"] - 30) <= 3 and abs(num["end_frame"] - 79) <= 3
    assert num["kept_share"] >= 0.4
    num, _ = tr.cut_one(b, ref)
    assert num["method"] == "whole_fallback" and (num["start_frame"], num["end_frame"]) == (0, 99)


def test_trim_and_same_sign_read_the_given_root(tmp_path):
    import rep12_same_sign as ss
    import rep12_trim as tr
    with pytest.raises(SystemExit, match="clips missing"):
        tr.cut_all("person9", "front", tmp_path)
    with pytest.raises(SystemExit, match=str(tmp_path).replace("\\", "\\\\")):
        ss.distances("person9", "front", tmp_path)


def test_trim_constants_are_person205s():
    import rep12_trim as tr
    assert tr.MIN_KEEP == 0.4 and tr.PAD_S == 0.0
    assert tr.FIELDS[:len(tr.rt.FIELDS)] == tr.rt.FIELDS


# ------------------------------------------------------------------------------------------------ person205 self-tests

@pytest.mark.skipif(not HAS_P205, reason="person205 not converted on this machine")
def test_selftest_trim_equals_frozen_rep_select():
    import rep12_trim as tr
    rows, _ = tr.cut_all("person205", "front")
    _, st = tr.compare_select(rows)
    assert st["same_start_and_end"] == 100 and st["words_with_any_difference"] == 0


@pytest.mark.skipif(not HAS_P205, reason="person205 not converted on this machine")
def test_selftest_same_sign_distances_equal_published():
    import rep12_same_sign as ss
    rows = ss.distances("person205", "front")
    _, st = ss.selftest(rows)
    assert st["words_equal_both_distances_or_both_blank"] == 100
    assert st["largest_abs_diff_vs_dict"] == 0 and st["largest_abs_diff_vs_hfad"] == 0


@pytest.mark.skipif(not HAS_P205 or os.environ.get("RUMOOZ_SLOW") != "1",
                    reason="slow (loads about 1,270 clips); set RUMOOZ_SLOW=1. Run by the CLI with --selftest instead")
def test_selftest_identity_equals_published():
    import rep12_identity_face as idf
    rows = idf.collect(("person205", "front"), [], log_every=10 ** 9)
    out, _ = idf.verdicts(rows, "person205_front")
    _, st = idf.compare_published(out)
    assert st["verdicts_different"] == 0 and st["ranks_different"] == 0 and st["largest_median_abs_diff"] <= 0.0005
