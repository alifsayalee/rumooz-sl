"""Stage H (PSL_SENTENCE_PLAN.md, Addendum 66): h_data's rules on small made-up data (no pack, no torch)."""
import numpy as np
import pytest

from rumooz_ml.psl_sent import h_data as H


def clip(n, step_ms=33.3, seed=0):
    rng = np.random.default_rng(seed)
    lm = rng.random((n, 75, 3)).astype(np.float32)
    vis = rng.random((n, 33)).astype(np.float32)
    t = np.round(np.arange(n) * step_ms).astype(np.float64)
    return lm, vis, t


def test_archives_and_keys():
    assert len(H.ARCHIVES) == 28 and len(H.NEW_ARCHIVES) == 26 and len(H.PERSONS) == 7
    assert all(k not in H.NEW_ARCHIVES for k in H.OLD_FRONT)
    key = H.clip_key("person101", "front-low", "aap-ka-nam-kya(what)-hy")
    assert key == "h/person101_front-low/pk-hfad-1_aap-ka-nam-kya(what)-hy"
    assert H.split_key(key) == ("person101", "front-low", "aap-ka-nam-kya(what)-hy")
    assert H.archive_url("person255", "right-high").endswith(
        "/v0.0.4/pk-hfad-1_person255_right-high.landmarks-mediapipe-v1m2p3-holistic-json.zip")
    m = H.ENTRY.match("pk-hfad-1_a(double-handed-letter)_person203_left-high.landmarks-mediapipe-v1m2p3-holistic.json")
    assert m and m.group(2) == "a(double-handed-letter)" and m.group(3) == "person203" and m.group(4) == "left-high"
    with pytest.raises(ValueError):
        H.split_key("person205/pk-hfad-1_aap")


def test_drop_frames_normal_clip_untouched():
    lm, vis, t = clip(40)
    lm2, vis2, t2, info = H.drop_frames(lm, vis, t)
    assert info["dropped_time"] == 0 and info["dropped_repeat"] == 0 and len(lm2) == 40
    assert np.array_equal(lm2, lm) and np.array_equal(t2, t)
    # an exact repeat in a 30 fps clip stays (the rule is for fast clips only)
    lm[5] = lm[4]
    assert H.drop_frames(lm, vis, t)[3]["dropped_repeat"] == 0


def test_drop_frames_time_stamps():
    lm, vis, t = clip(10)
    t[4] = t[3]                    # the same time stamp again
    t[7] = t[5]                    # a time stamp that goes back
    lm2, _, t2, info = H.drop_frames(lm, vis, t)
    assert info["dropped_time"] == 2 and len(lm2) == 8 and (np.diff(t2) > 0).all()
    assert np.array_equal(lm2, lm[[0, 1, 2, 3, 5, 6, 8, 9]])


def test_drop_frames_repeats_in_a_fast_clip():
    base, vis, _ = clip(20, seed=1)
    lm = np.repeat(base, 4, axis=0)                     # every frame four times, 120 a second
    vis4 = np.repeat(vis, 4, axis=0)
    t = np.round(np.arange(80) * (1000.0 / 120.0)).astype(np.float64)
    lm2, vis2, t2, info = H.drop_frames(lm, vis4, t)
    assert info["fps_file"] > 100 and info["dropped_repeat"] == 60 and len(lm2) == 20
    assert np.array_equal(lm2, base) and np.array_equal(t2, t[::4])
    assert 29 < info["fps_kept"] < 32
    # missing points count as equal
    lm[:, 33:54] = np.nan
    assert H.drop_frames(lm, vis4, t)[3]["dropped_repeat"] == 60


def test_drop_frames_keeps_frames_without_points():
    base, vis, _ = clip(10, seed=2)
    lm = np.repeat(base, 2, axis=0)                     # 60 a second, every frame twice
    lm[6:12] = np.nan                                   # six frames in which nothing was found
    t = np.round(np.arange(20) * (1000.0 / 60.0)).astype(np.float64)
    lm2, _, t2, info = H.drop_frames(lm, np.repeat(vis, 2, axis=0), t)
    assert info["dropped_repeat"] == 7                  # the 7 repeats outside the stretch without points
    assert np.isnan(lm2).all(axis=(1, 2)).sum() == 6    # the stretch keeps its six frames


def test_gloss_tokens_and_rows():
    own = [{"key": "hfad_m1/pk-hfad-1_aao", "source": "hfad", "token": "come", "person": "hfad_m1"},
           {"key": "person205/pk-hfad-1_aao", "source": "hfad", "token": "come", "person": "person205"},
           {"key": "person255/pk-hfad-1_kam", "source": "hfad", "token": "work", "person": "person255"},
           {"key": "psl_dict/12-come", "source": "dict", "token": "come", "person": "psl_dict"}]
    gt = H.gloss_tokens(own)
    assert gt == {"aao": "come", "kam": "work"}
    keys = [H.clip_key(p, c, g) for p in ("person101", "person205", "person255") for c in ("front", "right")
            for g in ("aao", "kam", "a-sentence")]
    rows = H.train_rows(keys, gt, ("hfad_m1", "person205", "person255"), "all4")
    assert {r["person"] for r in rows} == {"person101"} and len(rows) == 4
    assert {r["token"] for r in rows} == {"come", "work"} and all(r["pack"] == "h" for r in rows)
    front = H.train_rows(keys, gt, ("hfad_m1", "person205", "person255"), "front")
    assert len(front) == 2 and {r["camera"] for r in front} == {"front"}
    why = H.forbidden(keys, rows, ("hfad_m1", "person205", "person255"))
    assert set(why) == set(keys) - {r["key"] for r in rows}
    assert all("held-out" in why[k] for k in keys if "/person2" in k or k.startswith("h/person2"))
    everyone = H.train_rows(keys, gt, (), "all4")
    assert len(everyone) == 12 and not (set(H.forbidden(keys, everyone, ())) & {r["key"] for r in everyone})
    with pytest.raises(ValueError):
        H.forbidden(keys, everyone, ("person205",))
    with pytest.raises(ValueError):
        H.gloss_tokens(own + [{"key": "person255/pk-hfad-1_aao", "source": "hfad", "token": "go", "person": "person255"}])
    with pytest.raises(ValueError):
        H.train_rows(keys, gt, (), "side")


def test_people_of_the_signer_curve():
    gt = {"aao": "come", "kam": "work"}
    held = ("hfad_m1", "person205", "person255")
    keys = [H.clip_key(p, c, g) for p in ("person101", "person151", "person203", "person205")
            for c in ("front", "right") for g in ("aao", "kam")]
    assert H.people_list("") is None and H.people_list(None) is None
    assert H.people_list("person151, person101,person101") == ("person101", "person151")
    with pytest.raises(ValueError):
        H.people_list("person999")
    assert H.people_tag(("person151", "person101")) == "p101-151"
    assert H.run_name("front", "HFAD3", 27658, ("person101", "person151")) == "H2_front_p101-151_HFAD3_27658"
    assert H.run_name("front", "HFAD3", 27658) == "H1_front_HFAD3_27658"
    assert len(H.train_rows(keys, gt, held, "front")) == 6                    # no list = every person not held out
    one = H.train_rows(keys, gt, held, "front", ("person101",))
    assert len(one) == 2 and {r["person"] for r in one} == {"person101"}
    two = H.train_rows(keys, gt, held, "all4", ("person101", "person203"))
    assert len(two) == 8 and {r["person"] for r in two} == {"person101", "person203"}
    why = H.forbidden(keys, one, held)                                        # the others are refused, not trained
    assert set(why) == set(keys) - {r["key"] for r in one}
    with pytest.raises(ValueError):
        H.train_rows(keys, gt, held, "front", ("person205",))                 # a held-out person cannot be named
