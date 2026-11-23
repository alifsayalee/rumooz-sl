"""scripts/analysis/rep12_archive_check.py on synthetic archives and converted folders (no torch, no real data).

Checks the v2 rules (plan HFAD_REP12_PLAN.md §3, §9): the committed role rule; the model string of EVERY entry; 788
distinct glosses; the hand check on the SIGNING hand (more pose-wrist travel), not the better-found hand.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("rep12_archive_check", ROOT / "scripts" / "analysis" / "rep12_archive_check.py")
ac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ac)

OURS = ac.our_glosses()
P, A = "person999", "front"


def _glosses(n=788):
    extra = [f"filler{i}" for i in range(n - len(OURS))]
    return OURS + extra


def _zip(path: Path, glosses, bad_model_at=None) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for i, g in enumerate(glosses):
            stem = f"pk-hfad-1_{g}_{P}_{A}"
            model = "OtherModel:9" if i == bad_model_at else ac.MODEL
            meta = {"metadata": {"size": {"height": 1920, "width": 1080}, "description": stem, "model": model},
                    "frames": []}
            z.writestr(f"{stem}.landmarks-mediapipe-v1m2p3-holistic.json", json.dumps(meta))
    return path


def _archive(path: Path) -> int:
    return ac.main(["archive", "--zip", str(path), "--signer", P, "--angle", A])


def test_role_rule_is_the_committed_one():
    assert round(ac.role_u("person205"), 4) == 0.5292     # plan §3; configs/rep12_roles.csv
    assert round(ac.role_u("person255"), 4) == 0.9127
    assert ac.SALT == "rumooz-hfad-rep12-roles-v1" and ac.TEST_BELOW == 0.40


def test_archive_passes_and_reads_every_model(tmp_path, capsys):
    assert _archive(_zip(tmp_path / "ok.zip", _glosses())) == 0
    assert _archive(_zip(tmp_path / "bad.zip", _glosses(), bad_model_at=500)) == 1   # not the first entry
    assert "model strings" in capsys.readouterr().out


def test_archive_needs_788_distinct_glosses(tmp_path, capsys):
    g = _glosses()
    g[-1] = g[-2]                                        # 788 entries, 787 distinct
    assert _archive(_zip(tmp_path / "dup.zip", g)) == 1
    assert "787 distinct glosses" in capsys.readouterr().out


def _converted(d: Path, signing: str, signing_rate: float, other_rate: float = 1.0) -> Path:
    d.mkdir()
    rows = []
    t = np.linspace(0, 2 * np.pi, 40)
    for g in _glosses():
        row = {"file": f"pk-hfad-1_{g}.npz", "gloss": g, "fps": "30.0", "width": "1080", "height": "1920",
               "pose_rate": "1.0", "face_rate": "1.0", "lhand_wrist_match": "1.0", "rhand_wrist_match": "1.0",
               "duration_s": "1.3", "validate": "ok",
               "left_hand_rate": str(signing_rate if signing == "left" else other_rate),
               "right_hand_rate": str(signing_rate if signing == "right" else other_rate)}
        rows.append(row)
        if g in OURS:
            lm = np.full((len(t), 543, 3), 0.5, dtype=np.float32)
            lm[:, 11, :2], lm[:, 12, :2] = (0.6, 0.4), (0.4, 0.4)          # shoulders
            moving = ac.L_WRIST if signing == "left" else ac.R_WRIST
            lm[:, moving, 0] = 0.5 + 0.1 * np.cos(t)
            lm[:, moving, 1] = 0.5 + 0.1 * np.sin(t)
            np.savez(d / row["file"], lm=lm, meta=np.array(json.dumps({"width": 1080, "height": 1920})))
    with open(d / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return d


@pytest.mark.parametrize("signing", ["right", "left"])
def test_signing_hand_is_the_hand_that_moves(tmp_path, capsys, signing):
    d = _converted(tmp_path / "c", signing, signing_rate=0.8)
    assert ac.main(["converted", "--dir", str(d)]) == 0
    assert json.loads(capsys.readouterr().out)["signing_hand"] == signing


def test_resting_hand_found_does_not_hide_a_lost_signing_hand(tmp_path, capsys):
    # right hand signs but is found in 10% of frames; the resting left hand is found in 100%: max(left, right) would pass
    d = _converted(tmp_path / "c", "right", signing_rate=0.10, other_rate=1.0)
    assert ac.main(["converted", "--dir", str(d)]) == 1
    assert "signing (right) hand found in a median of 0.1" in capsys.readouterr().out
