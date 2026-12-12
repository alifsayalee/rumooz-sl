"""
Integration tests on the real, built sign library (data/ is git-ignored: these skip when it is missing).
Requirements FR-13, FR-14, NFR-11 (data integrity), NFR-12 (reproducible build).
"""
import json
import random
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from conftest import CLIPS_MIKO, CLIPS_V4, HFAD_CLIPS, need
import config

SAMPLE = 300          # clips checked against the JSON schema (all clips are checked for existence)
SEED = 42


def entries(index):
    return [e for es in index.values() for e in es]


def check_folder(folder):
    folder = need(folder)
    index = json.loads((folder / "clips_index.json").read_text(encoding="utf-8"))
    listed = {e["file"] for e in entries(index)}
    on_disk = {p.relative_to(folder).as_posix() for p in folder.glob("*/*.json")}
    return index, listed, on_disk


@pytest.mark.parametrize("folder", [CLIPS_V4, CLIPS_MIKO, HFAD_CLIPS], ids=["jensen", "miko", "hfad"])
def test_IT01_every_index_entry_has_a_clip_and_every_clip_is_indexed(folder):
    index, listed, on_disk = check_folder(folder)
    assert listed, "empty index"
    assert listed - on_disk == set(), f"index lists missing clips: {sorted(listed - on_disk)[:5]}"
    assert on_disk - listed == set(), f"clips not in the index: {sorted(on_disk - listed)[:5]}"


@pytest.mark.parametrize("folder", [CLIPS_V4, CLIPS_MIKO, HFAD_CLIPS], ids=["jensen", "miko", "hfad"])
def test_IT02_clips_match_the_shared_clip_contract(folder, schema):
    folder = need(folder)
    files = sorted(folder.glob("*/*.json"))
    for f in random.Random(SEED).sample(files, min(SAMPLE, len(files))):
        c = json.loads(f.read_text(encoding="utf-8"))
        jsonschema.validate(c, schema)
        n = c["frames"]
        assert 0 <= c["active"][0] < c["active"][1] <= n - 1, f.name
        for bone, q in c["tracks"].items():
            assert len(q) == 4 * n, f"{f.name} {bone}"
            norms = np.linalg.norm(np.asarray(q).reshape(-1, 4), axis=1)
            assert np.all(np.abs(norms - 1) < 0.01), f"{f.name} {bone}: not unit quaternions"


def test_IT03_miko_has_a_clip_for_every_jensen_sign():
    _, jensen, _ = check_folder(CLIPS_V4)
    _, miko, _ = check_folder(CLIPS_MIKO)
    assert jensen == miko


def test_IT04_hfad_has_the_credit_category():
    index, _, _ = check_folder(HFAD_CLIPS)
    assert all((e.get("category") or "").startswith("HFAD") for e in entries(index))


REBUILD = ["1-adjectives/5410-able", "101-english-alphabet/134-a_v1"]


@pytest.mark.parametrize("video", REBUILD)
def test_IT05_rebuilding_a_sign_from_its_landmarks_gives_the_stored_clip(video, schema):
    """dictionary landmarks -> clean_v4 -> retarget_v2 -> contact_v3, exactly as build_clips_v4.py"""
    import clean_v4
    import contact_v3
    import retarget_v2
    npz = need(config.LANDMARKS_DIR / f"{video}.npz")
    stored = json.loads(need(CLIPS_V4 / f"{video}.json").read_text(encoding="utf-8"))
    meta = {k: stored.get(k) for k in ("id", "gloss", "english", "urdu", "roman_urdu", "category", "variant",
                                        "handshape", "source_video")}
    quiet = lambda *a, **k: None  # noqa: E731
    c = clean_v4.clean(dict(np.load(npz)), log=quiet)
    clip = retarget_v2.build_clip(c, meta, occlusion_hold=True)
    clip, rep = contact_v3.resolve(clip)
    clip = json.loads(json.dumps(clip, default=float))
    jsonschema.validate(clip, schema)
    assert rep["max_overlap_cm"]["after"] <= rep["max_overlap_cm"]["before"]
    assert rep["max_wrist_push_cm"] <= 100 * contact_v3.MAX_PUSH + 0.05
    assert clip["frames"] == stored["frames"] and clip["active"] == stored["active"]
    for bone, q in stored["tracks"].items():
        assert np.allclose(clip["tracks"][bone], q, atol=2e-3), bone


@pytest.mark.parametrize("folder", [CLIPS_V4, CLIPS_MIKO, HFAD_CLIPS], ids=["jensen", "miko", "hfad"])
def test_IT06_every_clip_active_range_lies_inside_the_clip(folder):
    """all clips (not a sample): regression test for defect D-09"""
    import re
    from concurrent.futures import ThreadPoolExecutor
    head = re.compile(rb'"frames":(\d+),"active":\[(\d+),(\d+)\]')
    files = sorted(need(folder).glob("*/*.json"))

    def bad(f):
        with open(f, "rb") as fh:
            m = head.search(fh.read(4000))
        if not m:
            c = json.loads(f.read_text(encoding="utf-8"))
            n, (a0, a1) = c["frames"], c["active"]
        else:
            n, a0, a1 = map(int, m.groups())
        return None if 0 <= a0 < a1 <= n - 1 else f"{f.relative_to(folder).as_posix()} active {a0}-{a1}, frames {n}"

    with ThreadPoolExecutor(16) as ex:
        problems = [b for b in ex.map(bad, files) if b]
    assert problems == [], f"{len(problems)} clips, e.g. {problems[:3]}"
