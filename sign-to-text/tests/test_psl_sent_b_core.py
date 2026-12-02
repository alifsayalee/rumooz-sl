"""Stage B data plumbing (PSL_SENTENCE_PLAN.md, Addendum 7), numpy only: label tokens, repetition split on
synthetic curves (with the data helper's real cut rule), vocabulary, zip-backed reading, streaming pack."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml.psl_sent.b_io import SourceReader, split_spec, zip_spec  # noqa: E402
from rumooz_ml.psl_sent.b_labels import is_cslr_only, parse_keyword_list, parse_label_tokens  # noqa: E402
from rumooz_ml.psl_sent.b_packing import StreamingPackWriter, blank_outside_49  # noqa: E402
from rumooz_ml.psl_sent.b_reps import (group_by_longest_gap, overlap_share, split_dictionary,  # noqa: E402
                                       split_sentence)
from rumooz_ml.psl_sent.b_vocabulary import build_vocab  # noqa: E402
from rumooz_ml.psl_sent.features import BODY_POSE_IDX, IDX49  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load(ROOT / "scripts/psl_sent/psl_data_common.py", "psl_data_common_for_b_tests")


# ------------------------------------------------------------------ label tokens
def test_label_tokens_keep_brackets_with_their_word():
    assert parse_label_tokens("what i (me) water drink go") == ["what", "i (me)", "water", "drink", "go"]
    assert parse_label_tokens("cslr:close door") == ["cslr:close", "door"]
    assert parse_label_tokens("what you cslr:soft-drink drink want") == ["what", "you", "cslr:soft-drink", "drink", "want"]
    assert parse_label_tokens("free (at liberty) go") == ["free (at liberty)", "go"]
    assert parse_label_tokens("aaia(came) that") == ["aaia(came)", "that"]
    assert parse_label_tokens("  a   b ") == ["a", "b"]
    with pytest.raises(ValueError):
        parse_label_tokens("a (b")
    with pytest.raises(ValueError):
        parse_label_tokens("a b)")
    assert parse_keyword_list("i (me); help; you") == ["i (me)", "help", "you"]
    assert parse_keyword_list("") == []
    assert is_cslr_only("cslr:deaf") and not is_cslr_only("deaf")


def test_real_cslr_glosses_parse():
    with open(ROOT / "configs/psl_sent/cslr_glosses.csv", encoding="utf-8", newline="") as f:
        rows = {r["sentence_no"]: r for r in csv.DictReader(f)}
    assert parse_label_tokens(rows["13"]["lemmas"]) == ["what", "i (me)", "water", "drink", "go"]
    assert parse_label_tokens(rows["10"]["lemmas"]) == ["i (me)", "house", "come"]
    assert parse_label_tokens(rows["7"]["lemmas"]) == ["what", "you", "tv", "see", "want"]
    for r in rows.values():
        toks = parse_label_tokens(r["lemmas"])
        assert toks and all(t.count("(") == t.count(")") for t in toks)


# ------------------------------------------------------------------ repetition split (real cut rule)
def synth_video(raises, t=150, rest_y=0.7, up_y=0.4, dip=None):
    """(T, 75, 2): shoulders at y 0.4 (width 0.2), right wrist at rest_y, rising to up_y in each (a, b) of
    `raises`; the right hand is found only while raised. dip = frames inside a raise where the wrist drops."""
    xy = np.full((t, 75, 2), np.nan, np.float32)
    xy[:, 11] = (0.6, 0.4)
    xy[:, 12] = (0.4, 0.4)
    xy[:, 13] = (0.65, 0.55)
    xy[:, 14] = (0.35, 0.55)
    xy[:, 15] = (0.62, rest_y)
    xy[:, 16] = (0.38, rest_y)
    for a, b in raises:
        xy[a:b + 1, 16, 1] = up_y
        xy[a:b + 1, 54:75] = np.array([0.38, up_y], np.float32) + np.linspace(0, 0.03, 21)[:, None]
    for a, b in dip or []:
        xy[a:b + 1, 16, 1] = rest_y
        xy[a:b + 1, 54:75] = np.nan
    return xy


def test_dictionary_video_with_two_clear_repetitions_splits_in_two():
    lm = synth_video([(20, 50), (90, 120)])
    pieces, info = split_dictionary(lm, 25.0, 1, 1, C.segment_sign)
    assert info["clean"] and info["n_runs"] == 2 and len(pieces) == 2
    p1, p2 = pieces
    assert (p1.start, p2.end) == (0, 149) and p1.end + 1 == p2.start and 50 < p1.end < 90
    assert p1.sign_start <= 20 <= 50 <= p1.sign_end < p2.start <= p2.sign_start <= 90 and p2.sign_end >= 120
    assert (p1.repetition, p2.repetition) == (1, 2)
    assert not any(f.startswith("reps_unclear") for f in p1.flags + p2.flags)


@pytest.mark.parametrize("raises", [[(20, 50)], [(10, 30), (60, 80), (110, 130)], [(20, 70), (100, 110)]])
def test_dictionary_video_without_two_clear_repetitions_is_one_row(raises):
    lm = synth_video(raises)
    pieces, info = split_dictionary(lm, 25.0, 1, 1, C.segment_sign)
    assert not info["clean"] and len(pieces) == 1
    p = pieces[0]
    assert p.repetition == 0 and "reps_unclear" in p.flags and (p.start, p.end) == (0, 149)
    assert p.sign_start <= raises[0][0] and p.sign_end >= raises[-1][1]


def test_sentence_video_split_at_the_longest_rest():
    # each repetition of the sentence has a short drop between two signs; the longest rest is between the reps
    lm = synth_video([(15, 60), (120, 165)], t=200, dip=[(36, 46), (141, 151)])
    pieces, info = split_sentence(lm, 25.0, 1, 1, C.segment_sign)
    assert info["clean"] and len(pieces) == 2
    p1, p2 = pieces
    assert p1.sign_start <= 15 and p1.sign_end >= 60 and p2.sign_start <= 120 and p2.sign_end >= 165
    assert 60 < p1.end < 120


def test_group_and_overlap_helpers():
    assert group_by_longest_gap([(0, 10), (15, 20), (60, 70), (75, 80)]) == [(0, 20), (60, 80)]
    assert group_by_longest_gap([(0, 10)]) is None
    assert overlap_share((0, 10), (0, 10)) == 1.0
    assert overlap_share((0, 10), (5, 15)) == pytest.approx(0.5)
    assert overlap_share((0, 10), (20, 30)) == 0.0
    assert overlap_share((0, 10), (2, 4)) == pytest.approx(0.2)      # relative to the longer interval


# ------------------------------------------------------------------ vocabulary
def test_vocabulary_from_index_rows():
    rows = [
        {"source": "dict", "lemma": "water", "label": ""},
        {"source": "dict", "lemma": "water", "label": ""},
        {"source": "hfad", "lemma": "water", "label": ""},
        {"source": "hfad", "lemma": "i (me)", "label": ""},
        {"source": "hfad_sentence", "lemma": "", "label": json.dumps(["i (me)", "water"])},
        {"source": "cslr", "lemma": "", "label": json.dumps(["what", "i (me)", "cslr:deaf"])},
        {"source": "fesf", "lemma": "", "label": json.dumps(["water", "eye", "eye"])},
        {"source": "fesf", "lemma": "", "label": ""},
    ]
    v = build_vocab(rows)
    assert v["tokens"] == ["i (me)", "water", "cslr:deaf"]
    assert v["counts"]["water"] == {"dict": 2, "hfad": 1} and v["counts"]["cslr:deaf"] == {"dict": 0, "hfad": 0}
    assert v["label_tokens_without_single_sign_clip"]["cslr"] == {"what": 1}
    assert v["label_tokens_without_single_sign_clip"]["fesf"] == {"eye": 2}
    assert v["sentence_clips_all_tokens_in_vocab"] == {"cslr": 0, "fesf": 0, "hfad_sentence": 1}
    assert v["sentence_clips_with_label"]["fesf"] == 1
    assert build_vocab(list(reversed(rows)))["tokens"] == v["tokens"]      # order of the rows does not matter


# ------------------------------------------------------------------ zip-backed reading
def _npz_bytes(t=12, seed=0, with_t=True):
    rng = np.random.default_rng(seed)
    lm = rng.uniform(0, 1, (t, 543, 3)).astype(np.float16)
    buf = io.BytesIO()
    arrays = {"lm": lm, "meta": np.asarray(json.dumps({"fps": 30.0, "width": 1280, "height": 720})),
              "vis": rng.uniform(0, 1, (t, 33)).astype(np.float16)}
    if with_t:
        arrays["t_ms"] = np.arange(t) * 33.3
    np.savez_compressed(buf, **arrays)
    return buf.getvalue(), lm


def test_zip_backed_reading_equals_file_reading(tmp_path):
    data, lm = _npz_bytes()
    (tmp_path / "a.npz").write_bytes(data)
    with zipfile.ZipFile(tmp_path / "chunk.zip", "w") as z:
        z.writestr("1-adjectives/5410-able.npz", data)
    spec = zip_spec(tmp_path / "chunk.zip", "1-adjectives/5410-able.npz")
    assert split_spec(spec)[1] == "1-adjectives/5410-able.npz"
    with SourceReader() as r:
        a = r.load(str(tmp_path / "a.npz"))
        b = r.load(spec)
    assert np.array_equal(a.xy75, b.xy75) and np.array_equal(a.xy75, lm[:, :75, :2].astype(np.float32))
    assert a.sha256 == b.sha256 == hashlib.sha256(data).hexdigest()
    assert b.meta["fps"] == 30.0 and b.t_ms is not None and b.vis.shape == (12, 33)


# ------------------------------------------------------------------ streaming pack
def _write_small_pack(path, work, clips):
    w = StreamingPackWriter(path, work)
    for k, (xy, vis, t) in enumerate(clips):
        w.add(xy, vis, t, key=f"dict/c/{k}#r1", signer="psl_dict", gloss="w", src_path=f"s{k}", fps=30.0,
              width=1280, height=720, sign_start=1, sign_end=len(xy) - 2, segment_ok=True, source="dict",
              label="", lemma="w", group=f"g{k}", repetition=1, flags="", file_start=3, file_end=3 + len(xy) - 1,
              src_sha256="x")
    return w.close({"test": True})


def test_resample_raw_25_flags_by_nearer_frame():
    from rumooz_ml.psl_sent.b_packing import resample_raw_25
    xy = np.full((4, 75, 2), np.nan, np.float32)
    xy[:, 16] = [[0.1, 0.5], [0.2, 0.5], [np.nan, np.nan], [0.4, 0.5]]   # right wrist missing in frame 2
    vis = np.arange(4 * 33, dtype=np.float32).reshape(4, 33)
    out, v, t, src_t = resample_raw_25(xy, vis, np.array([0.0, 50.0, 100.0, 150.0]), 20.0)
    assert np.allclose(t, [0, 40, 80, 120])
    x = out[:, 16, 0]
    assert x[0] == pytest.approx(0.1) and x[1] == pytest.approx(0.18)          # 40 ms: between two found frames
    assert np.isnan(x[2]) and np.isnan(x[3])                                    # 80 / 120 ms: nearer frame (100) missing
    assert np.array_equal(v[:, 0], vis[[0, 1, 2, 2], 0])                         # visibility of the nearer frame
    assert np.isnan(out[:, 17]).all()                                            # a point outside the 49 stays NaN


def test_streaming_pack_is_readable_49_points_only_and_deterministic(tmp_path):
    rng = np.random.default_rng(1)
    clips = [(rng.uniform(0, 1, (n, 75, 2)).astype(np.float32), rng.uniform(0, 1, (n, 33)).astype(np.float32),
              np.arange(n) * 33.3) for n in (7, 11, 5)]
    clips[2] = (clips[2][0], None, None)
    info = _write_small_pack(tmp_path / "p.npz", tmp_path / "w1", clips)
    assert info["n_clips"] == 3 and info["n_frames"] == 23 and not (tmp_path / "w1").exists()
    _write_small_pack(tmp_path / "q.npz", tmp_path / "w2", clips)
    assert (tmp_path / "p.npz").read_bytes() == (tmp_path / "q.npz").read_bytes()
    pk = PointsPack(tmp_path / "p.npz")
    other = np.setdiff1d(np.arange(75), IDX49)
    assert np.isnan(pk.xy[:, other]).all() and np.isnan(pk.vis[:, np.setdiff1d(np.arange(33), list(BODY_POSE_IDX))]).all()
    r = pk.raw("dict/c/1#r1")
    exp, _ = blank_outside_49(clips[1][0], clips[1][1])
    assert np.array_equal(r.xy75, exp.astype(np.float32), equal_nan=True)
    assert (r.sign_start, r.sign_end) == (1, 9) and r.t_ms is not None
    r2 = pk.raw("dict/c/2#r1")
    assert r2.vis is None and r2.t_ms is None
    with np.load(tmp_path / "p.npz", allow_pickle=False) as z:
        assert list(z["source"]) == ["dict"] * 3 and list(z["file_start"]) == [3, 3, 3]


def test_b_pack_script_on_a_tiny_index(tmp_path):
    datas = []
    for k in range(2):
        data, _ = _npz_bytes(t=20, seed=k, with_t=(k == 0))
        (tmp_path / f"v{k}.npz").write_bytes(data)
        datas.append(data)
    with zipfile.ZipFile(tmp_path / "c.zip", "w") as z:
        z.writestr("cat/9-x.npz", datas[1])
    cols = ["clip_id", "source", "person", "npz", "start", "end", "sign_start", "sign_end", "n_frames_file", "fps",
            "width", "height", "sign_id", "lemma", "label", "group", "repetition", "split_hint", "flags"]
    rows = [dict(clip_id="dict/a#r1", npz=str(tmp_path / "v0.npz"), start=0, end=9, sign_start=2, sign_end=8,
                 repetition=1, source="dict", lemma="w"),
            dict(clip_id="dict/a#r2", npz=str(tmp_path / "v0.npz"), start=10, end=19, sign_start=12, sign_end=17,
                 repetition=2, source="dict", lemma="w"),
            dict(clip_id="cslr/S1", npz=zip_spec(tmp_path / "c.zip", "cat/9-x.npz"), start=0, end=19, sign_start=0,
                 sign_end=19, repetition=0, source="cslr", label=json.dumps(["what", "i (me)"]))]
    idx = tmp_path / "idx.csv"
    with open(idx, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({**{c: "" for c in cols}, "person": "psl_dict", "n_frames_file": 20, "fps": 30, "width": 1280,
                        "height": 720, **r})
    bp = _load(ROOT / "scripts/psl_sent/b_pack.py", "b_pack_script")
    out = tmp_path / "b.npz"
    assert bp.main(["--index", str(idx), "--out", str(out)]) == 0
    pk = PointsPack(out)
    assert pk.keys == ["dict/a#r1", "dict/a#r2", "cslr/S1"]
    r2 = pk.raw("dict/a#r2")
    # 10 frames at 30 fps (t_ms 333..633 ms) -> 25 fps grid over 0.3 s: 8 frames; sign 12..17 -> 2..7 at 30 fps
    assert len(r2.xy75) == 8 and r2.fps == 25.0 and np.allclose(r2.t_ms, np.arange(8) * 40.0)
    assert (r2.sign_start, r2.sign_end) == (round(2 * 33.3 / 40), round(7 * 33.3 / 40))
    src = np.load(io.BytesIO(datas[0]), allow_pickle=False)["lm"][10:20, :75, :2].astype(np.float32)
    assert np.allclose(r2.xy75[0, IDX49], src[0, IDX49], atol=2e-3)          # first frame kept
    assert np.isnan(r2.xy75[:, np.setdiff1d(np.arange(75), IDX49)]).all()
    s1 = pk.raw("cslr/S1")                                                     # no time stamps: frame / fps
    assert len(s1.xy75) == 16 and s1.t_ms is not None and s1.fps == 25.0      # 20 frames at 30 fps = 0.633 s
    with np.load(out, allow_pickle=False) as z:
        assert json.loads(str(z["label"][2])) == ["what", "i (me)"]
    man = list(csv.DictReader(open(out.with_name("b_manifest.csv"), encoding="utf-8")))
    assert [m["rows"] for m in man] == ["2", "1"] and man[0]["sha256"] == hashlib.sha256(datas[0]).hexdigest()


# ================================================================== part 2: held-out sets, guards, composer, scoring
from rumooz_ml.psl_sent.b_compose import BComposer, B_AUG  # noqa: E402
from rumooz_ml.psl_sent.b_data import (BanRuns, BannedRunError, BGuard, ForbiddenClipError, PLAN_NEW_WORDS,  # noqa: E402
                                       banned_runs, forbidden_for_run, held_out, new_words, pack_columns, read_cslr,
                                       read_folds, training_sentences)
from rumooz_ml.psl_sent.b_scoring import (b1_beats_b0, clip_stats, content, match_twins, per_sentence,  # noqa: E402
                                          reference_lines, word_spotting)
from rumooz_ml.psl_sent.pack import prepare  # noqa: E402

EXTRA = ["mother", "father", "eat", "book", "pen"]


def synth_world(tmp: Path, n_cslr=5):
    """A tiny stage-B pack (25 fps): every non-cslr label lemma and EXTRA as a dictionary video (2 repetitions)
    and an HFAD clip; n_cslr CSLR clips per sentence; 2 psl.org.pk videos (2 repetitions); 2 HFAD real sentences.
    Returns (pack path, vocab path, folds dir)."""
    cs = read_cslr(ROOT)
    lemmas = sorted({t for s in cs.values() for t in s.tokens if not t.startswith("cslr:")} | set(EXTRA))
    w = StreamingPackWriter(tmp / "bpack.npz", tmp / "work")

    def add(key, source, xy, lemma="", label="", group="", rep=0, person="psl_dict"):
        t = len(xy)
        w.add(xy, np.ones((t, 33), np.float32), np.arange(t) * 40.0, key=key, signer=person, gloss=lemma,
              src_path=key, fps=25.0, width=1, height=1, sign_start=2, sign_end=t - 3, segment_ok=True, source=source,
              label=label, lemma=lemma, group=group, repetition=rep, flags="", file_start=0, file_end=t - 1,
              src_sha256="x")

    for i, lem in enumerate(lemmas):
        for rep in (1, 2):
            add(f"dict/c/{i}-x#r{rep}", "dict", synth_video([(8, 22)], t=30 + i % 5), lem, group=f"dict/c/{i}-x", rep=rep)
        add(f"person205/pk-hfad-1_{i}", "hfad", synth_video([(6, 20)], t=28), lem, group=f"hfad:{i}", person="person205")
    for no, s in sorted(cs.items()):
        for k in range(n_cslr):
            add(f"cslr/S{no}{k:02d}", "cslr", synth_video([(5, 60)], t=70 + k), label=json.dumps(list(s.tokens)),
                group=f"cslr:{no}", person="unknown")
    for wid in ("4266", "4290"):
        for rep in (1, 2):
            add(f"fesf/{wid}-x#r{rep}", "fesf", synth_video([(5, 50)], t=60), label=json.dumps(["you"]),
                group=f"fesf:{wid}", rep=rep, person="unknown")
    for g in ("a", "b"):
        add(f"hfad_m1/pk-hfad-1_s{g}", "hfad_sentence", synth_video([(5, 40)], t=50), label=json.dumps(["you", "go"]),
            group=f"hfad:s{g}", person="hfad_m1")
    w.close({"test": True})
    cslr_only = sorted({t for s in cs.values() for t in s.tokens if t.startswith("cslr:")})
    vocab = tmp / "b_vocab.json"
    vocab.write_text(json.dumps({"tokens": lemmas + cslr_only}), encoding="utf-8")
    mtl = _load(ROOT / "scripts/psl_sent/b_make_test_lists.py", "b_make_test_lists_for_tests")
    assert mtl.main(["--pack", str(tmp / "bpack.npz"), "--out", str(tmp / "folds"), "--vocab", str(vocab)]) == 0
    return tmp / "bpack.npz", vocab, tmp / "folds"


def test_sets_new_words_and_banned_runs_from_the_label_file():
    cs = read_cslr(ROOT)
    for r in ("R1", "R2", "R3"):
        assert {w for v in new_words(cs, r).values() for w in v} == PLAN_NEW_WORDS[r]
        assert len(held_out(cs, r)) == 3 and len(training_sentences(cs, r)) == 11
    assert held_out(cs, "R1") == [7, 8, 12]
    runs = banned_runs(cs)
    for r in (("what", "you", "hungry"), ("you", "hungry"), ("you", "tv", "see", "want"), ("door", "shut"),
              ("you", "understand"), ("i (me)", "house", "come"), ("i (me)", "water", "drink", "go")):
        assert r in runs
    ban = BanRuns(runs)
    assert ban.find(["mother", "you", "hungry", "is"]) == ("you", "hungry")
    assert ban.find(["you", "tv", "see"]) is None and ban.find(["tv", "see", "want"]) is None   # pairs stay allowed
    with pytest.raises(BannedRunError):
        ban.check(["we", "door", "shut", "tomorrow"])


def test_lists_and_guards_on_a_synthetic_pack(tmp_path):
    pack, vocab, folds = synth_world(tmp_path)
    sets, t2, t5 = read_folds(folds)
    assert sets["sets"]["R1"]["held_out"] == [7, 8, 12]
    assert all(len(v) == 1 for v in t2["clips"].values()) and len(t2["clips"]) == 14     # 20 % of 5 clips
    assert {it["lemma"] for it in t5["items"]} == set(EXTRA)                            # never a label word
    assert all(it["clip_id"].endswith("#r2") for it in t5["items"])
    cols = pack_columns(pack)
    why = forbidden_for_run(cols, "B1", "R1", sets, t2, t5)
    keys = [str(k) for k in cols["key"]]
    held_keys = [k for k in keys if k.startswith(("cslr/S7", "cslr/S8", "cslr/S12"))]
    assert held_keys and all(k in why for k in held_keys)
    assert all(k in why for k in keys if k.startswith(("fesf/", "hfad_m1/")))
    assert all(it["clip_id"] in why for it in t5["items"])
    t2_train = [k for no, ids in t2["clips"].items() if int(no) not in (7, 8, 12) for k in ids]
    assert all(k in why for k in t2_train)
    allowed_cslr = [k for k in keys if k.startswith("cslr/") and k not in why]
    assert len(allowed_cslr) == 11 * 4
    why0 = forbidden_for_run(cols, "B0", None, sets, t2, t5)
    assert all(k in why0 for k in keys if k.startswith("cslr/"))
    pk = PointsPack(pack, guard=BGuard(why, why))
    with pytest.raises(ForbiddenClipError):
        pk.raw(held_keys[0])
    with pytest.raises(ForbiddenClipError):
        pk.raw(t5["items"][0]["clip_id"])
    with pytest.raises(ForbiddenClipError):
        pk.raw(t2_train[0])
    pk.raw(allowed_cslr[0])


def _composer(tmp_path, arm, seed=0, sentences=None):
    from rumooz_ml.psl_sent.tight import tight_cut_raw
    pack, vocab, folds = synth_world(tmp_path)
    cs = read_cslr(ROOT)
    sets, t2, t5 = read_folds(folds)
    cols = pack_columns(pack)
    why = forbidden_for_run(cols, arm, "R1" if arm == "B1" else None, sets, t2, t5)
    pk = PointsPack(pack, guard=BGuard(why, why))
    tokens = json.loads(vocab.read_text(encoding="utf-8"))["tokens"]
    clips, tight, real = {}, {}, {}
    for k, s, lem, g in zip(cols["key"], cols["source"], cols["lemma"], cols["group"]):
        k, s, lem, g = str(k), str(s), str(lem), str(g)
        if k in why:
            continue
        if s in ("dict", "hfad"):
            raw = pk.raw(k)
            c = prepare(raw)
            tc = tight_cut_raw(raw)
            tight[k] = None if tc.fallback else (tc.start, tc.end)
            clips.setdefault(lem, []).append(c)
        elif s == "cslr" and arm == "B1":
            real.setdefault(int(g.split(":")[1]), []).append(prepare(pk.raw(k)))
    sents = sentences or [("mother", "eat"), ("father", "book", "pen"), ("you", "tv", "see"), ("i (me)", "house")]
    return BComposer(arm, clips, tight, sents, BanRuns(banned_runs(cs)), tokens, 600, seed,
                     real_clips=real or None, real_labels={n: s.tokens for n, s in cs.items()} if arm == "B1" else None)


def test_composer_mix_mirror_real_speed_and_determinism(tmp_path, monkeypatch):
    import rumooz_ml.psl_sent.b_compose as bc
    import rumooz_ml.psl_sent.compose as cp
    comp = _composer(tmp_path, "B1")
    mirrors, speeds = [0], []
    real_mirror = cp.aug_mirror
    monkeypatch.setattr(cp, "aug_mirror", lambda s: (mirrors.__setitem__(0, mirrors[0] + 1), real_mirror(s))[1])
    real_speed = bc.aug_speed
    monkeypatch.setattr(bc, "aug_speed", lambda s, f: (speeds.append(f), real_speed(s, f))[1])
    n = 600
    kinds = [comp.example(i)[2] for i in range(n)]
    share = {k: kinds.count(k) / n for k in ("real", "written", "single", "random")}
    assert 0.25 < share["real"] < 0.35                                      # 3 in 10
    assert 0.37 < share["written"] < 0.47 and 0.10 < share["single"] < 0.18 and 0.10 < share["random"] < 0.18
    assert 0.20 < mirrors[0] / n < 0.30                                     # mirror 1 in 4
    assert len(speeds) == kinds.count("real") and all(0.8 <= f <= 1.25 for f in speeds)   # ONE factor per real clip
    for i in (0, 7, 31):
        f1, t1, k1 = comp.example(i)
        f2, t2, k2 = comp.example(i)
        assert t1 == t2 and k1 == k2 and np.array_equal(f1, f2)
    held = {("what", "you", "tv", "see", "want"), ("what", "you", "english", "speak", "know"), ("what", "you", "hungry")}
    assert not any(tuple(comp.example(i)[1]) in held for i in range(200))
    assert B_AUG.p_mirror == 0.25


def test_composer_b0_never_real_and_never_a_banned_run(tmp_path):
    comp = _composer(tmp_path, "B0")
    ban = BanRuns(banned_runs(read_cslr(ROOT)))
    kinds = []
    for i in range(400):
        f, toks, kind = comp.example(i)
        kinds.append(kind)
        assert ban.find(toks) is None
    assert "real" not in kinds and 0.52 < kinds.count("written") / 400 < 0.68
    (tmp_path / "x").mkdir()
    with pytest.raises(BannedRunError):
        _composer(tmp_path / "x", "B0", sentences=[("mother", "you", "hungry")])


# ------------------------------------------------------------------ scoring on hand examples
def test_content_wer_and_new_word_recall_by_hand():
    lab = ("what", "you", "tv", "see", "want")
    assert content(lab, ["what", "you", "tv", "want"]) == (["tv", "see", "want"], ["tv", "want"])
    assert content(lab, ["what", "tv", "see", "want"]) == (["tv", "see", "want"], ["what", "tv", "see", "want"])
    assert content(("what", "i (me)", "water"), ["what", "water"]) == (["i (me)", "water"], ["water"])
    assert content(("door", "shut"), ["door"]) == (["door", "shut"], ["door"])
    s = clip_stats(lab, ["what", "you", "tv", "want"], new=["tv", "see"], train_labels=[("what", "you", "ready")])
    assert (s["content"].errors, s["content"].ref_len) == (1, 3) and (s["new_found"], s["new_total"]) == (1, 2)
    assert not s["exact"] and not s["memorised"]
    s2 = clip_stats(lab, ["what", "you", "ready"], new=["tv"], train_labels=[("what", "you", "ready")])
    assert s2["memorised"] and s2["new_found"] == 0
    labels = {7: lab, 12: ("what", "you", "hungry")}
    rows = [{"sentence": 7, "hyp": list(lab)}, {"sentence": 7, "hyp": []}, {"sentence": 12, "hyp": ["what", "you", "hungry"]}]
    ps = per_sentence(rows, labels, {7: ["tv", "see"], 12: ["hungry"]}, [])
    assert ps[7]["content_wer"] == pytest.approx(0.5) and ps[12]["content_wer"] == 0.0
    assert ps["average"]["content_wer"] == pytest.approx(0.25)            # plain average of the sentences
    assert ps["pooled"]["content_wer"] == pytest.approx(3 / 7)             # pooled over the clips
    assert ps[7]["new_word_recall"] == pytest.approx(0.5) and ps["average"]["new_word_recall"] == pytest.approx(0.75)


def test_reference_lines_by_hand():
    labels = {1: ("what", "you", "hungry"), 2: ("what", "you", "ready"), 3: ("door", "shut"), 4: ("what", "you", "go")}
    ref = reference_lines([1, 2], labels, train=[3, 4])
    assert ref["silent"]["content_wer"] == 1.0
    assert ref["best_training_label"]["content_wer"] == 1.0                     # 'go' / 'door shut' read nothing
    assert ref["best_fixed_answer"]["content_wer"] == pytest.approx(0.5)        # 'hungry' (or 'ready'): one of two right
    assert ref["best_fixed_answer"]["answer"] in (["hungry"], ["ready"])


def _ps(vals):
    from fractions import Fraction
    d = {n: {"_content_frac": Fraction(v).limit_denominator(1000)} for n, v in vals.items()}
    d["average"] = {"_content_frac": sum((x["_content_frac"] for x in d.values()), Fraction(0)) / len(vals)}
    return d


def test_b5_rule_by_hand():
    s = [7, 8, 12]
    b0 = [_ps({7: 0.9, 8: 0.9, 12: 0.9}), _ps({7: 0.95, 8: 0.85, 12: 1.0})]
    good = [_ps({7: 0.5, 8: 0.6, 12: 0.7}), _ps({7: 0.6, 8: 0.7, 12: 0.8})]
    r = b1_beats_b0(good, b0, s)
    assert r["beats"] and r["average_difference_points"] == pytest.approx(100 * (0.9166667 - 0.65), abs=0.1)
    tie = [_ps({7: 0.5, 8: 0.85, 12: 0.7}), _ps({7: 0.6, 8: 0.7, 12: 0.8})]    # S8: 0.85 is not below B0's 0.85
    assert not b1_beats_b0(tie, b0, s)["beats"]
    small = [_ps({7: 0.85, 8: 0.8, 12: 0.84}), _ps({7: 0.84, 8: 0.84, 12: 0.84})]
    r = b1_beats_b0(small, b0, s)
    assert r["both_b1_below_both_b0_in_each_sentence"] and not r["difference_at_least_10"] and not r["beats"]


def test_word_spotting_and_twins():
    rows = [{"group": "fesf:1", "hyp": ["you", "hungry", "go"]}, {"group": "fesf:2", "hyp": []}]
    ws = word_spotting(rows, {"fesf:1": ["you", "hungry", "eye"], "fesf:2": ["door"]}, {"you", "hungry", "door"})
    assert ws["recall"] == pytest.approx(2 / 3) and ws["precision"] == pytest.approx(2 / 3)   # 'eye' has no token
    cs = read_cslr(ROOT)
    with open(ROOT / "data/manifests/psl_real_sentences_test.csv", encoding="utf-8", newline="") as f:
        fe = [{"word_id": r["id"], "english": r["english"], "english_other": r["english_other"]}
              for r in csv.DictReader(f) if r["source"] == "psl.org.pk"]
    tw = {(t["sentence_no"], t["fesf_word_id"]) for t in match_twins(cs, fe)}
    for pair in ((12, "4266"), (14, "4285"), (7, "4290"), (1, "4274"), (2, "4280"), (2, "4308"), (3, "4293"),
                 (4, "4267"), (5, "4281"), (6, "4292"), (8, "4291"), (9, "4265"), (10, "4277"), (15, "4282")):
        assert pair in tw
