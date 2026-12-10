"""Stage H, part 3 (Addendum 70): which clips a sentence-model run may add (rumooz_ml/psl_sent/h3_data.py)."""
import json

import pytest

from rumooz_ml.psl_sent import h3_data as H3
from rumooz_ml.psl_sent import h_data as H


def b_cols():
    rows = []
    for sg in ("hfad_m1", "person205", "person255"):
        rows += [(f"{sg}/pk-hfad-1_aao", "hfad", sg, "come", ""), (f"{sg}/pk-hfad-1_tm", "hfad", sg, "you", ""),
                 (f"{sg}/pk-hfad-1_tm-aao", "hfad_sentence", sg, "", json.dumps(["you", "come"])),
                 (f"{sg}/pk-hfad-1_hm(we)-aaein", "hfad_sentence", sg, "", json.dumps(["we", "come"])),
                 (f"{sg}/pk-hfad-1_wo-gia-tha", "hfad_sentence", sg, "", json.dumps(["that", "gia", "tha"])),
                 (f"{sg}/pk-hfad-1_no-list", "hfad_sentence", sg, "", "")]
    rows.append(("psl_dict/12-come", "dict", "psl_dict", "come", ""))
    return {n: [r[i] for r in rows] for i, n in enumerate(("key", "source", "signer", "lemma", "label"))}


def h_pack():
    keys, lemmas = [], []
    for p in ("person101", "person151", "person205", "person206"):
        for c in ("front", "right"):
            if (p, c) == ("person205", "front"):
                continue
            for g, lem in (("aao", "come"), ("tm", "you"), ("other", ""), ("tm-aao", ""), ("hm(we)-aaein", ""),
                           ("wo-gia-tha", ""), ("no-list", "")):
                keys.append(H.clip_key(p, c, g))
                lemmas.append(lem)
    return keys, lemmas


def test_held_words_lemmas_labels():
    cols = b_cols()
    held = H3.held_word_keys(cols)
    assert len(held) == 6 and all(k.split("/")[0] in H3.HELD for k in held)
    assert "psl_dict/12-come" not in held and not any("tm-aao" in k for k in held)
    assert H3.gloss_lemmas(cols) == {"aao": "come", "tm": "you"}
    labels = H3.sentence_labels(cols)
    assert labels == {"tm-aao": ("you", "come"), "hm(we)-aaein": ("we", "come"), "wo-gia-tha": ("that", "gia", "tha")}
    assert H3.sentence_numbers(labels) == {"hm(we)-aaein": 9001, "tm-aao": 9002, "wo-gia-tha": 9003}
    assert H3.trained_sentences(labels, None) == []
    assert H3.trained_sentences(labels, "all") == ["hm(we)-aaein", "tm-aao", "wo-gia-tha"]
    assert H3.trained_sentences(labels, "half") == ["hm(we)-aaein", "wo-gia-tha"]
    bad = b_cols()
    bad["lemma"][0] = "go"
    with pytest.raises(ValueError):
        H3.gloss_lemmas(bad)


def test_rows_and_guard():
    cols = b_cols()
    keys, lemmas = h_pack()
    gl, labels = H3.gloss_lemmas(cols), H3.sentence_labels(cols)
    one = H3.word_rows(keys, lemmas, gl, ("person101",))
    assert [r["key"] for r in one] == [H.clip_key("person101", "front", "aao"), H.clip_key("person101", "front", "tm")]
    assert {r["lemma"] for r in one} == {"come", "you"}
    five = H3.word_rows(keys, lemmas, gl, H3.FIVE)
    assert {r["person"] for r in five} == {"person101", "person151", "person206"} and len(five) == 6
    assert all(H.split_key(r["key"])[1] == "front" for r in five)
    sent = H3.sentence_rows(keys, labels, ["tm-aao"], H3.FIVE)
    assert len(sent) == 3 and {r["no"] for r in sent} == {9002} and all(r["label"] == ("you", "come") for r in sent)
    why = H3.forbidden(keys, five + sent)
    assert set(why) == set(keys) - {r["key"] for r in five + sent}
    assert all("held-out" in why[k] for k in keys if "person205" in k)          # every camera of a held-out person
    assert all(H.clip_key("person101", "right", g) in why for g in ("aao", "tm-aao"))
    with pytest.raises(ValueError):
        H3.word_rows(keys, lemmas, gl, ("person205",))                          # a held-out person cannot be added
    with pytest.raises(ValueError):
        H3.sentence_rows(keys, labels, ["no-list"], H3.FIVE)                    # a sentence without a label
    with pytest.raises(ValueError):
        H3.forbidden(keys, [{"key": H.clip_key("person205", "right", "aao")}])
    lem2 = list(lemmas)
    lem2[keys.index(H.clip_key("person101", "front", "aao"))] = "go"
    with pytest.raises(ValueError):
        H3.word_rows(keys, lem2, gl, ("person101",))


def test_arms():
    assert set(H3.ARMS) == {"w1", "w5", "w5s5", "w5s10"}
    assert H3.ARMS["w1"] == (("person101",), None) and H3.ARMS["w5s5"] == (H3.FIVE, "half")
    assert not set(H3.FIVE) & set(H3.HELD)
    assert H3.run_name("w5s5", 55316) == "H3_w5s5_HFAD3_55316"
