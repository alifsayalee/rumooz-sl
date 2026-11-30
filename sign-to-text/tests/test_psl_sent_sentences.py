"""PSL sentence writers (scripts/psl_sent/sentences.py and sentences_hfad.py): small checks on a few thousand
sentences made in memory. Nothing is written to data/ or results/."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))

import sent_common as sc  # noqa: E402
import sent_vocab as sv  # noqa: E402
import sentences as full  # noqa: E402
import sentences_hfad as hfad  # noqa: E402

N = 3000


@pytest.fixture(scope="module")
def vocab():
    return sv.load_vocab(ROOT)


@pytest.fixture(scope="module")
def ban(vocab):
    b = sc.BanList(ROOT)
    for r in b.rows:
        if r["signs"]:
            b.add_token_seq(tuple(vocab.lemma(vocab.gloss_key[g]) if g in vocab.gloss_key else "?" + g for g in r["signs"]))
    return b


def take(it, n=N):
    return list(itertools.islice(it, n))


def test_full_same_seed_same_sentences(vocab):
    a = take(full.iter_sentences(7, vocab, length_shares=None), 1500)
    b = take(full.iter_sentences(7, vocab, length_shares=None), 1500)
    c = take(full.iter_sentences(8, vocab, length_shares=None), 1500)
    assert a == b
    assert a != c


def test_full_every_lemma_is_in_the_vocabulary(vocab):
    lemmas = vocab.lemma_set()
    for rec in take(full.iter_sentences(1, vocab, length_shares=None)):
        assert rec["lemmas"] and all(tok in lemmas for tok in rec["lemmas"]), rec
        assert rec["kind"] in ("statement", "question", "command", "negative")
        assert rec["style"] in ("bare", "hfad")
        assert rec["english"] and rec["template"]


def test_full_no_test_sentence_gets_through_the_sink(vocab, ban):
    sink = sc.SentenceSink(None, ban, min_len=2, max_len=9)
    kept = []
    for rec in take(full.iter_sentences(2, vocab, length_shares=None)):
        if sink.add(rec):
            kept.append(rec)
    assert len(kept) > N // 2
    english = {sc.norm_english(r["english"]) for r in kept}
    assert not (english & ban.english)
    assert not ({tuple(r["lemmas"]) for r in kept} & ban.token_seqs)
    assert len({tuple(r["lemmas"]) for r in kept}) == len(kept)          # the sink drops repeats


def test_ban_list_holds_the_real_sentences(ban):
    assert sum(1 for r in ban.rows if r["source"] == "psl.org.pk") == 225
    assert ("we", "jaein", "gy") in ban.gloss_seqs
    assert ban.check("What is your name?", ["x", "y"]) == "same_english"
    assert ban.check("Are you hungry?", ["you", "hungry"]) == "same_english"
    assert ban.check("You are hungry.", ["you", "hungry"]) == "same_words"
    assert ban.check("The cat sleeps.", ["cat", "sleep"]) == ""


def test_hfad_tokens_are_hfad_signs_and_letters_only_spell():
    vocab_h = set(hfad.hfad_vocabulary(ROOT))
    assert len(vocab_h) == 775
    a = take(hfad.iter_sentences(5, vocab_h, length_shares=None))
    assert a == take(hfad.iter_sentences(5, vocab_h, length_shares=None))
    for rec in a:
        assert 2 <= len(rec["lemmas"]) <= 8
        assert all(tok in vocab_h for tok in rec["lemmas"]), rec
        if any("handed-letter" in tok for tok in rec["lemmas"]):
            assert rec["template"] == "letters.this_is", rec


def test_hfad_agreement_of_a_few_fixed_cases():
    s_i_f = hfad.Subj(["i(me)"], "I", "1", False, "f", owner="i", pron="i(me)")
    assert (s_i_f.cop(), s_i_f.fut(), s_i_f.went(), s_i_f.subj_form("go")) == ("am", "gi", "gei", "jaun")
    we = hfad.Subj(["we"], "we", "1", True, "m", owner="we", pron="we")
    assert (we.cop(), we.fut(), we.was(), we.subj_form("come"), we.hab()) == ("are", "gy", "thy", "aaein", "krty(do)")
    he = hfad.Subj(["that"], "he", "3", False, "m", pron="that")
    assert (he.cop(), he.fut(), he.came(), he.subj_form("do")) == ("is", "ga(will)", "aaia(came)", "kry")
    book = hfad.W("book", "book", "f")
    pen = hfad.W("pen", "pen", "m")
    assert s_i_f.of(book) == ["meri"] and s_i_f.of(pen) == ["mera"] and s_i_f.of(pen, True) == ["mery"]
    assert he.of(book) == ["that", "of(ki)"]


def test_english_helpers():
    assert sc.a_an("apple") == "an apple" and sc.a_an("book") == "a book" and sc.a_an("university") == "a university"
    assert sc.v3("wash clothes") == "washes clothes" and sc.v3("study") == "studies" and sc.v3("go") == "goes"
    assert sc.vpast("go to school") == "went to school" and sc.vpast("carry") == "carried" and sc.vpast("stop") == "stopped"
    assert sc.norm_english("I'm a student.") == "i am student" and sc.norm_english("Don't touch!") == "do not touch"
