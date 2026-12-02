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
    z0 = np.load(io.BytesIO(datas[0]), allow_pickle=False)
    src = z0["lm"][10:20, :75, :2].astype(np.float32)
    from rumooz_ml.psl_sent.features import found_mask
    f0 = found_mask(src[:, IDX49], z0["vis"][10:20].astype(np.float32))[0]  # the missing rule, on the source frame
    got = r2.xy75[0, IDX49]
    assert np.array_equal(np.isfinite(got).all(-1), f0)                       # missing points are NaN in the pack
    assert np.allclose(got[f0], src[0, IDX49][f0], atol=2e-3)                 # first frame kept where found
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

EXTRA = ["mother", "father", "eat", "book", "pen", "me", "i"]     # me / i: synonyms of i (me), never in test 5
TEST5_EXTRA = {"mother", "father", "eat", "book", "pen"}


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
    w.close({"test": True, "index_sha256": "synthetic-index"})
    cslr_only = sorted({t for s in cs.values() for t in s.tokens if t.startswith("cslr:")})
    vocab = tmp / "b_vocab.json"
    vocab.write_text(json.dumps({"tokens": lemmas + cslr_only, "index_sha256": "synthetic-index",
                                 "freeze_gate": {"passed": True}}), encoding="utf-8")
    mtl = _load(ROOT / "scripts/psl_sent/b_make_test_lists.py", "b_make_test_lists_for_tests")
    assert mtl.main(["--pack", str(tmp / "bpack.npz"), "--out", str(tmp / "folds"), "--vocab", str(vocab),
                     "--twins", str(tmp / "twins.csv")]) == 0
    write_pools(tmp / "pools", vocab, tmp / "bpack.npz")
    return tmp / "bpack.npz", vocab, tmp / "folds"


POOL = [("mother", "eat"), ("father", "book", "pen"), ("you", "tv", "see"), ("i (me)", "house"), ("school", "go", "mother")]


def write_pools(d: Path, vocab: Path, pack: Path, sentences=POOL):
    """Pool files as b_sentence_pool.py writes them, for seeds 0 and 1 (a fixed list instead of the writer)."""
    import gzip
    from rumooz_ml.psl_sent.b_data import sha256_file
    d.mkdir(parents=True, exist_ok=True)
    for seed in (0, 1):
        doc = {"vocab_sha256": sha256_file(vocab), "pack_sha256": sha256_file(pack), "seed": seed,
               "n": len(sentences), "seconds": 0.0, "counts": {"kept": len(sentences)},
               "sentences": [list(s) for s in sentences]}
        with gzip.GzipFile(d / f"b_pool_seed{seed}.json.gz", "wb", mtime=0) as f:
            f.write(json.dumps(doc).encode("utf-8"))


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
    assert {it["lemma"] for it in t5["items"]} == TEST5_EXTRA                           # never a label word or synonym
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
    assert all(it["clip_id"] in why0 for it in t5["items"])                           # B0 holds out test 5 too
    pk = PointsPack(pack, guard=BGuard(why, why))
    with pytest.raises(ForbiddenClipError):
        pk.raw(held_keys[0])
    with pytest.raises(ForbiddenClipError):
        pk.raw(t5["items"][0]["clip_id"])
    with pytest.raises(ForbiddenClipError):
        pk.raw(t2_train[0])
    pk.raw(allowed_cslr[0])


def _composer(tmp_path, arm, seed=0, sentences=None, only_lemmas=None, whole_lemmas=()):
    from rumooz_ml.psl_sent.tight import tight_cut_raw
    from rumooz_ml.psl_sent.b_data import make_ban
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
        if s in ("dict", "hfad") and (only_lemmas is None or lem in only_lemmas):
            raw = pk.raw(k)
            c = prepare(raw)
            tc = tight_cut_raw(raw)
            tight[k] = None if tc.fallback else (tc.start, tc.end)
            clips.setdefault(lem, []).append(c)
        elif s == "cslr" and arm == "B1":
            real.setdefault(int(g.split(":")[1]), []).append(prepare(pk.raw(k)))
    sents = sentences or [("mother", "eat"), ("father", "book", "pen"), ("you", "tv", "see"), ("i (me)", "house")]
    whole = {c.key for lem in whole_lemmas for c in clips.get(lem, [])}
    return BComposer(arm, clips, tight, sents, make_ban(ROOT), tokens, 600, seed,
                     real_clips=real or None, real_labels={n: s.tokens for n, s in cs.items()} if arm == "B1" else None,
                     whole_video_keys=whole)


def test_composer_mix_mirror_real_variations_and_determinism(tmp_path, monkeypatch):
    """Addendum 10: a real example is time-warped (1 to 4 stretches, speed 0.7 to 1.45 each) and is the clip alone
    (1 in 2), two real clips joined (1 in 4) or the clip with 1 or 2 stitched signs before or after it (1 in 4)."""
    import rumooz_ml.psl_sent.b_compose as bc
    import rumooz_ml.psl_sent.compose as cp
    comp = _composer(tmp_path, "B1")
    mirrors, speeds = [0], []
    real_mirror = cp.aug_mirror
    monkeypatch.setattr(cp, "aug_mirror", lambda s: (mirrors.__setitem__(0, mirrors[0] + 1), real_mirror(s))[1])
    real_speed = bc.aug_speed

    def spy(s, f):
        speeds.append(float(f))
        return real_speed(s, f)
    monkeypatch.setattr(bc, "aug_speed", spy)
    train = {tuple(comp.real_labels[k]) for k in comp.real_sents}
    held = {("what", "you", "tv", "see", "want"), ("what", "you", "english", "speak", "know"), ("what", "you", "hungry")}
    assert {tuple(v) for k, v in comp.real_labels.items() if k not in comp.real} == held
    # the ban for joined real examples: the held-out labels (also without `what`), never a training label
    assert comp.held_ban.find(("mother", "you", "hungry")) is not None
    assert comp.held_ban.find(("what", "you", "tv", "see", "want", "eat")) is not None
    assert all(comp.held_ban.find(t) is None for t in train)
    n = 1500
    kinds = []
    for i in range(n):
        k0 = len(speeds)
        f, toks, kind = comp.example(i)
        kinds.append(kind)
        t, used = tuple(toks), speeds[k0:]
        assert t not in held
        if not kind.startswith("real"):
            assert used == []                                   # stitched examples use compose()'s own speed step
            continue
        assert comp.held_ban.find(t) is None
        assert all(0.7 <= s <= 1.45 for s in used)
        if kind == "real":
            assert t in train and 1 <= len(used) <= 4          # one speed per stretch of the time warp
        elif kind == "real_pair":
            assert any(t[:len(a)] == a and t[len(a):] in train and t[len(a):] != a for a in train)
            assert 2 <= len(used) <= 8
        else:
            assert kind == "real_plus"
            assert any((t[:len(a)] == a or t[len(t) - len(a):] == a) and 1 <= len(t) - len(a) <= 2 for a in train)
            assert 2 <= len(used) <= 6
    n_real = sum(k.startswith("real") for k in kinds)
    share = {k: kinds.count(k) / n for k in ("written", "single", "random")}
    assert 0.26 < n_real / n < 0.34                                         # 3 in 10
    assert 0.42 < kinds.count("real") / n_real < 0.58                       # 1 in 2 of the real examples
    assert 0.18 < kinds.count("real_pair") / n_real < 0.32 and 0.18 < kinds.count("real_plus") / n_real < 0.32
    assert 0.37 < share["written"] < 0.47 and 0.10 < share["single"] < 0.18 and 0.10 < share["random"] < 0.18
    assert 0.20 < mirrors[0] / n < 0.30                                     # mirror 1 in 4, real examples too
    for i in (0, 7, 31, 64, 200):
        f1, t1, k1 = comp.example(i)
        f2, t2, k2 = comp.example(i)
        assert t1 == t2 and k1 == k2 and np.array_equal(f1, f2)
    assert B_AUG.p_mirror == 0.25 and bc.REAL_AUG.p_mirror == 0.25
    assert bc.REAL_AUG.size == (0.75, 1.25) and bc.REAL_SPEED == (0.7, 1.45) and bc.REAL_KINDS == (0.5, 0.25, 0.25)


def test_real_examples_frames_follow_the_label(tmp_path, monkeypatch):
    """Blind review, 3 Dec 2026: nothing tied the ORDER OF THE FRAMES to the order of the label. Every clip gets
    its own mark in one body point (x = k, y = k * k, so an in-between frame of a join, which lies on a straight
    line between two marks, is never mistaken for a clip); with the whole-example augmentation and the stretch
    switched off, the marks read from the frames of a real example must spell its label."""
    import rumooz_ml.psl_sent.b_compose as bc
    comp = _composer(tmp_path, "B1")
    monkeypatch.setattr(bc, "augment_example", lambda seq, rng, cfg=None: seq)
    monkeypatch.setattr(bc, "REAL_STRETCH_XY", 0.0)
    ident, k = {}, 0

    def mark(c, label):
        nonlocal k
        k += 1
        c.seq.xy[:, 0, 0], c.seq.xy[:, 0, 1] = float(k), float(k * k)
        c.seq.found[:, 0] = True
        ident[k] = tuple(label)
    for no in sorted(comp.real):
        for c in comp.real[no]:
            mark(c, comp.real_labels[no])
    for lem in sorted(comp.clips):
        for c in comp.clips[lem]:
            mark(c, (lem,))
    kinds = set()
    for i in range(900):
        seq, toks, kind = comp._real(np.random.default_rng([3, 0, i]))
        kinds.add(kind)
        x, y = seq.xy[:, 0, 0], seq.xy[:, 0, 1]
        ids = [int(round(float(a))) for a, b_ in zip(x, y)
               if abs(a - round(float(a))) < 1e-3 and abs(b_ - a * a) < 1e-2 and round(float(a)) >= 1]
        order = [a for j, a in enumerate(ids) if j == 0 or a != ids[j - 1]]
        assert sum((ident[a] for a in order), ()) == tuple(toks), (kind, order, toks)
        if kind == "real":
            assert len(order) == 1
        elif kind == "real_pair":
            assert len(order) == 2
        else:
            assert len(order) in (2, 3)
    assert kinds == {"real", "real_pair", "real_plus"}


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
    from rumooz_ml.psl_sent.b_scoring import mark_used
    used = {(t["sentence_no"], t["fesf_word_id"]) for t in mark_used(match_twins(cs, fe)) if t["used"]}
    assert (12, "4266") in used and (2, "4280") not in used                    # a tie is not used
    assert not any(n == 13 for n, _ in used) and not any(n == 9 for n, _ in used)   # below 0.5: not used


# ------------------------------------------------------------------ review items (fix, then freeze)
def test_synonym_ban_and_exact_hfad_sentences():
    from rumooz_ml.psl_sent.b_data import banned_exact_hfad, make_ban
    runs = banned_runs(read_cslr(ROOT))
    for r in (("me", "house", "come"), ("i", "house", "come"), ("me", "water", "drink", "go"),
              ("what", "me", "water", "drink", "go"), ("what", "i", "water", "drink", "go")):
        assert r in runs
    ban = make_ban(ROOT)
    assert ban.find(["tomorrow", "me", "house", "come"]) == ("me", "house", "come")
    exact = banned_exact_hfad(ROOT)
    assert len(exact) == 10 and all("me" not in s for s in exact)
    s = sorted(exact)[0]
    assert ban.find(list(s)) == tuple(s) and ban.find(list(s) + ["mother"]) is None     # whole sequence only


def test_pool_drops_banned_and_synonym_runs(monkeypatch):
    import itertools
    bsp = _load(ROOT / "scripts/psl_sent/b_sentence_pool.py", "b_sentence_pool_for_tests")
    from rumooz_ml.psl_sent.b_data import make_ban
    recs = [["me", "house", "come"], ["what", "me", "water", "drink", "go"], ["mother", "eat"],
            ["i", "house", "come"], ["you", "tv", "see"], ["you", "hungry"], ["father", "book"]]
    monkeypatch.setattr(bsp.st, "iter_sentences", lambda seed, vocabulary: itertools.cycle({"lemmas": r} for r in recs))
    monkeypatch.setattr(bsp, "restricted_vocab", lambda lemmas: [])
    lem = {"me", "i", "i (me)", "house", "come", "what", "water", "drink", "go", "mother", "eat", "you", "tv", "see",
           "hungry", "father", "book"}
    sents, info = bsp.make_pool(0, lem, make_ban(ROOT), 6, log=None)
    assert set(sents) == {("mother", "eat"), ("you", "tv", "see"), ("father", "book")}
    assert info["counts"]["dropped_banned"] >= 4
    assert bsp.alias("me") == "i (me)"


def test_random_order_never_emits_a_synonym_run(tmp_path):
    from rumooz_ml.psl_sent.b_data import make_ban
    only = {"me", "i", "i (me)", "house", "come", "what", "water", "drink", "go"}
    comp = _composer(tmp_path, "B0", only_lemmas=only, sentences=[("house", "come", "water")])
    ban = make_ban(ROOT)
    seen = [comp.example(i)[1] for i in range(400)]
    assert not any(ban.find(s) for s in seen)
    assert any(len(s) >= 3 for s in seen)


def test_whole_video_clips_are_single_sign_only(tmp_path):
    comp = _composer(tmp_path, "B0", whole_lemmas=["pen"], sentences=[("mother", "eat"), ("father", "book")])
    for i in range(300):
        f, toks, kind = comp.example(i)
        if len(toks) > 1:
            assert "pen" not in toks
    assert any(comp.example(i)[1] == ["pen"] for i in range(2000))
    (tmp_path / "y").mkdir()
    with pytest.raises(ValueError):
        _composer(tmp_path / "y", "B0", whole_lemmas=["pen"], sentences=[("father", "book", "pen")])


def test_run_start_checks_refuse_stale_inputs(tmp_path):
    from rumooz_ml.psl_sent.b_data import RefusedError, check_run_inputs
    pack, vocab, folds = synth_world(tmp_path)
    cols = pack_columns(pack)
    sets, t2, t5 = read_folds(folds)
    assert check_run_inputs(pack, vocab, cols, sets, t2, t5) == []
    bad_sets = dict(sets, pack_sha256="0" * 64)
    assert "another pack" in check_run_inputs(pack, vocab, cols, bad_sets, t2, t5)[0]
    t2b = {"clips": dict(t2["clips"], **{"1": ["cslr/nope"]})}
    assert "test-2" in check_run_inputs(pack, vocab, cols, sets, t2b, t5)[0]
    t5b = {"items": t5["items"] + [{"clip_id": "dict/x#r2", "lemma": "x"}]}
    assert "test-5" in check_run_inputs(pack, vocab, cols, sets, t2, t5b)[0]
    with pytest.raises(RefusedError):
        forbidden_for_run(cols, "B1", "R1", sets, t2, t5b)
    v = json.loads(vocab.read_text(encoding="utf-8"))
    vocab.write_text(json.dumps(dict(v, index_sha256="other")), encoding="utf-8")
    assert "clip indexes" in check_run_inputs(pack, vocab, cols, sets, t2, t5)[0]
    vocab.write_text(json.dumps(dict(v, freeze_gate={"passed": False, "label_lemmas_without_single_sign_clip": {"x": []}})),
                     encoding="utf-8")
    assert "freeze gate" in check_run_inputs(pack, vocab, cols, sets, t2, t5)[0]


REAL_INDEX = ROOT / "data/manifests/psl_b_clip_index.csv"


@pytest.mark.skipif(not REAL_INDEX.exists(), reason="stage-B clip index not on this machine")
def test_pack_features_equal_source_features_for_every_source(tmp_path):
    """Features of a packed clip (25 fps at pack time) = features made from its source file by the stage-A
    pipeline (features.prepare_clip): same length, same flags, points within float16 / median rounding."""
    from rumooz_ml.psl_sent.features import prepare_clip, to_features
    rows = list(csv.DictReader(open(REAL_INDEX, encoding="utf-8", newline="")))
    pick = []
    for src in ("hfad", "hfad_sentence", "dict", "cslr", "fesf"):
        pick += [r for r in rows if r["source"] == src][:4]
    idx = tmp_path / "idx.csv"
    with open(idx, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(pick)
    bp = _load(ROOT / "scripts/psl_sent/b_pack.py", "b_pack_for_features_test")
    assert bp.main(["--index", str(idx), "--out", str(tmp_path / "p.npz")]) == 0
    pk = PointsPack(tmp_path / "p.npz")
    with SourceReader(ROOT) as rd:
        for r in pick:
            p = rd.load(r["npz"])
            a0, a1 = int(r["start"]), int(r["end"])
            src = prepare_clip(p.xy75[a0:a1 + 1].astype(np.float16).astype(np.float32),
                               None if p.vis is None else p.vis[a0:a1 + 1].astype(np.float16).astype(np.float32),
                               None if p.t_ms is None else p.t_ms[a0:a1 + 1], float(r["fps"]),
                               float(r["width"]), float(r["height"]))
            fa = to_features(src.seq)
            fb = to_features(prepare(pk.raw(r["clip_id"])).seq)
            assert fa.shape == fb.shape, r["clip_id"]
            assert np.array_equal(fa[:, 182:], fb[:, 182:]), r["clip_id"]          # every flag the same
            assert np.abs(fa[:, :182] - fb[:, :182]).max() < 0.05, r["clip_id"]


def test_composer_is_deterministic_across_processes(tmp_path):
    import subprocess
    probe = ROOT / "tests" / "psl_sent_b_probe.py"
    outs = []
    for k in range(2):                       # one after the other (never two at once)
        d = tmp_path / f"p{k}"
        d.mkdir()
        res = subprocess.run([sys.executable, "-I", str(probe), str(d)], capture_output=True, text=True, timeout=600)
        assert res.returncode == 0, res.stderr[-2000:]
        outs.append(res.stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1] and len(outs[0]) == 64
