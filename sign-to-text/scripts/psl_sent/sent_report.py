r"""Recording list (first draft) and the sentence report, from the files that sentences.py, sentences_hfad.py and
sent_keywords.py wrote. Reads only; every number in the two outputs is taken from those files by this script.

    .venv\Scripts\python -I scripts\psl_sent\sent_report.py --read-notes results\psl_sent\quality_read_notes.json

Outputs: results/psl_sent/recording_list_v0.md, recording_list_v0.csv, sentences_report.md
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sent_common as sc  # noqa: E402
import sent_vocab as sv  # noqa: E402

ROOT = sc.ROOT
RES = ROOT / "results" / "psl_sent"
SENT = ROOT / "data" / "sentences"

# About 400 everyday, classroom and function words written by hand (not taken from any data file).
CORE = """i me my you your we us our he she it they them this that these those who what where when why how which whose
    yes no not please thank sorry hello goodbye welcome and or but because if with without in on at to from for of about
    before after under over near far here there now today tomorrow yesterday always never sometimes often again soon later
    early late morning afternoon evening night day week month year time hour minute monday tuesday wednesday thursday friday
    saturday sunday january february march april may june july august september october november december
    one two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty hundred thousand first second third
    be have do go come eat drink sleep sit stand walk run jump play read write draw learn study teach understand know think
    remember forget ask answer tell say speak talk listen hear see look watch show give take bring send buy sell pay make cook
    wash clean open close put get find lose keep use help need want like love hate feel hurt cry laugh smile wait stop start
    finish begin try work live stay leave arrive return meet visit call follow carry push pull throw catch cut break fix build
    wear grow fly swim ride drive travel win count measure copy repeat explain share choose change can must should will
    mother father brother sister son daughter husband wife grandfather grandmother uncle aunt cousin baby child children
    boy girl man woman friend family parents neighbour teacher student principal doctor nurse police driver farmer shopkeeper
    school class classroom lesson homework exam test question answer book notebook page pen pencil eraser ruler bag board
    chair table desk door window room floor wall house home kitchen bathroom bed clock light fan computer phone picture map
    paper letter word sentence name number colour story subject math english urdu science history
    food water milk tea bread rice roti egg meat fish chicken fruit apple banana mango orange vegetable potato onion salt sugar
    breakfast lunch dinner plate cup glass spoon knife bottle
    head hand foot leg arm eye ear nose mouth tooth hair face body stomach back pain fever cold cough medicine hospital sick well
    happy sad angry afraid tired hungry thirsty good bad big small long short tall new old young hot cold warm clean dirty
    easy difficult fast slow right wrong beautiful ugly rich poor strong weak full empty same different important ready busy
    free safe dangerous expensive cheap heavy light sweet sour red blue green yellow black white brown pink
    cat dog cow goat horse bird hen lion elephant monkey snake tree flower grass sun moon star sky rain wind cloud river sea
    mountain road street city village country market shop bank mosque park office bus car train bicycle money price job
    game football cricket music song gift party birthday holiday weather summer winter many much more less some all every
    very too also only together alone deaf hearing sign language interpreter"""
ALIAS = {"my": "mine@pronouns", "your": "you", "he": "that", "she": "that", "they": "that", "it": "it", "not": "not", "no": "not",
         "thank": "thank you", "colour": "color", "math": "math", "phone": "mobile phone", "home": "house", "vegetable": "vegetables",
         "hundred": "100", "thousand": "one thousand", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "ten": "10",
         "exam": "examination@classroom", "four": "four@numbers", "six": "six@numbers", "orange": "orange@fruits", "fast": "fast@adjectives",
         "free": "free@adjectives", "march": "march@calendar-time", "play": "play game", "police": "police officer",
         "park": "park@buildings-places", "glass": "glass@kitchen", "grandfather": "grandfather paternal",
         "grandmother": "grandmother paternal", "uncle": "uncle chacha", "aunt": "aunt khala", "friend": "friend female",
         "football": "football", "cricket": "cricket@sports-games", "song": "sing", "sign": "sign language", "language": "language",
         "cold": "cold weather", "warm": "warm weather", "thirsty": "thirst", "right": "right correct", "important": "necessary",
         "sour": "sour", "these": "this", "those": "that", "them": "them", "wash": "wash clothes", "watch": "see", "look": "see",
         "fly": "fly@verbs", "grow": "grow plant", "leave": "leave chorna", "stop": "stop ahead", "hearing": "hearing", "board": "blackboard",
         "tv": "tv television", "neighbour": "neighbour", "second": "second position", "fruit": "fruit", "star": "star", "wind": "wind"}
NOT_REAL = {"stop": "only the road sign \"stop ahead\"", "second": "only \"second position\" / \"second time\"",
            "wash": "only \"wash clothes / dishes / face\"", "watch": "counted as present through \"see\"",
            "look": "counted as present through \"see\"", "song": "counted as present through the verb \"sing\""}


EXTRA_NOTE = {
    "students": "plural of an existing sign (student): may need no recording, ask a signer how plurals are shown",
    "boys": "plural of an existing sign (boy): may need no recording", "girls": "plural of an existing sign (girl): may need no recording",
    "last night": "a phrase; `yesterday` + `night` may do", "can@ability": "the verb can (be able to); the dictionary only has can = tin",
    "bark@sound": "to bark; the dictionary only has bark of a tree", "how many": "a real psl.org.pk entry, but in the test set",
    "thank you": "a real psl.org.pk entry, but in the test set", "person": "the dictionary has people, man, woman, human",
    "classmate": "the dictionary has colleagues, friend", "driver": "the dictionary has bus driver, rickshaw driver",
}


def load_json(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def sample_lines(path: Path, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    keep: list[str] = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < n:
                keep.append(line)
            else:
                j = rng.randrange(i + 1)
                if j < n:
                    keep[j] = line
    rng.shuffle(keep)
    return [json.loads(x) for x in keep]


def md_table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--read-notes", default=str(RES / "quality_read_notes.json"))
    args = ap.parse_args(argv)
    RES.mkdir(parents=True, exist_ok=True)
    st = load_json(SENT / "psl_sentences_v0_stats.json")
    counts = load_json(SENT / "psl_sentences_v0_lemma_counts.json")
    hst = load_json(SENT / "psl_sentences_hfad_v0_stats.json")
    kw_path = RES / "fesf_sentence_keywords_summary.json"
    kw = load_json(kw_path) if kw_path.exists() else {}
    notes = load_json(Path(args.read_notes)) if Path(args.read_notes).exists() else {}
    vocab = sv.load_vocab(ROOT)
    by_base: dict[str, list[str]] = {}
    for key in vocab.entries:
        by_base.setdefault(key.split("@")[0], []).append(key)

    # ------------------------------------------------------------------ recording list, part (a): missing words
    one = Counter(st["blocked_by_one_missing_word"])
    more = Counter(st["blocked_with_other_missing_words"])
    tpl = st["blocked_templates"]
    real_need: Counter = Counter()
    kw_csv = ROOT / "data" / "manifests" / "fesf_sentence_keywords.csv"
    if kw_csv.exists():
        with open(kw_csv, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                for wd in r["no_sign_words"].split("; "):
                    if wd:
                        real_need[wd] += 1
    ban = sc.BanList(ROOT)
    for r in ban.rows:
        if r["source"] != "psl.org.pk":
            for g in r["signs"]:
                if g not in vocab.gloss_key:
                    real_need[g] += 1
    core_words = CORE.split()
    core_missing = {}
    for wd in dict.fromkeys(core_words):
        key = ALIAS.get(wd, wd)
        if key not in vocab.entries and wd not in by_base:
            core_missing[wd] = ""
        elif wd in NOT_REAL and not NOT_REAL[wd].startswith("counted"):
            core_missing[wd] = NOT_REAL[wd]
    test_single = {r["english"].lower() for r in ban.rows if r["source"] == "psl.org.pk"}
    cand = set(one) | set(more) | set(core_missing) | {w for w in real_need}
    rows_a = []
    for wd in cand:
        base = wd.split("@")[0]
        if wd in vocab.entries:
            continue
        src = []
        if wd in one or wd in more:
            src.append("needed by sentence templates")
        if base in core_missing or wd in core_missing:
            src.append("core everyday / classroom list")
        if real_need.get(wd) or real_need.get(base):
            src.append("word of a real test sentence")
        note = core_missing.get(base, "")
        if wd in EXTRA_NOTE:
            note = (note + "; " if note else "") + EXTRA_NOTE[wd]
        if base in test_single:
            note = (note + "; " if note else "") + "psl.org.pk has this only as an entry of its `sentences` category, which the word table keeps as test-only"
        if base in by_base and wd not in vocab.entries:
            note = (note + "; " if note else "") + f"the dictionary has the spelling with another meaning ({', '.join(sorted(by_base[base]))})"
        n_real = real_need.get(wd, 0) + (real_need.get(base, 0) if base != wd else 0)
        reason = f"alone it would unlock {one.get(wd, 0)} of the sentences that were drawn and thrown away"
        if more.get(wd):
            reason += f", {more[wd]} more together with other missing words"
        if n_real:
            reason += f"; needed by {n_real} real test sentence(s)"
        if not one.get(wd) and not more.get(wd):
            reason = ("in the core list" if base in core_missing else "") + (f"; needed by {n_real} real test sentence(s)" if n_real else "")
            reason = reason.strip("; ") or "listed"
        rows_a.append({"word": base, "unlock_alone": one.get(wd, 0), "unlock_with_others": more.get(wd, 0),
                       "templates": len(tpl.get(wd, [])), "real_test_sentences": n_real, "found_by": " + ".join(src), "reason": reason,
                       "note": note})
    rows_a.sort(key=lambda r: (-r["unlock_alone"], -r["unlock_with_others"], -r["real_test_sentences"], r["word"]))

    # ------------------------------------------------------------------ part (b): frequent one-signer lemmas
    rows_b = []
    rank = 0
    for lem, (n_tok, n_sent, signers) in sorted(counts.items(), key=lambda x: -x[1][1]):
        rank += 1
        if signers == 1:
            rows_b.append({"lemma": lem, "sentences": n_sent, "tokens": n_tok, "rank_among_all_lemmas": rank, "signers": signers,
                           "reason": f"in {n_sent} of {st['n_sentences']} sentences (rank {rank} of all lemmas), only one signer"})
    with open(RES / "recording_list_v0.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["part", "rank", "word_or_lemma", "unlock_alone", "unlock_with_others", "templates", "real_test_sentences",
                    "sentences_with_lemma", "signers_now", "found_by", "reason", "note"])
        for i, r in enumerate(rows_a, 1):
            w.writerow(["missing", i, r["word"], r["unlock_alone"], r["unlock_with_others"], r["templates"], r["real_test_sentences"], "", 0,
                        r["found_by"], r["reason"], r["note"]])
        for i, r in enumerate(rows_b, 1):
            w.writerow(["few_signers", i, r["lemma"], "", "", "", "", r["sentences"], r["signers"], "sentence file", r["reason"], ""])
    drawn = st["candidates_drawn"]
    md = ["# PSL recording list, first draft (v0)", "",
          f"Made by `scripts/psl_sent/sent_report.py` from `data/sentences/psl_sentences_v0_stats.json` (vocabulary: **{st['vocabulary_mode']}**). "
          "Full lists: `recording_list_v0.csv`.", "",
          "## Part (a): words we have NO usable sign for", "",
          "Where the candidates come from: (i) English words of the 225 real psl.org.pk sentences and of the real HFAD sentences that "
          "match no sign, (ii) a hand-written core list of about 400 everyday and classroom words, (iii) words that the sentence "
          "templates ask for.", "",
          f"How the count works: while {st['n_sentences']:,} sentences were written, the writer also drew sentences that need a word "
          f"without a sign and threw them away. `unlock alone` = how many DIFFERENT thrown-away sentences were missing only this one "
          f"word; `with others` = missing this word and at least one more. Repeats are removed only among the first 1.2 million "
          f"thrown-away sentences (memory limit); after that every thrown-away sentence is counted, so large counts are somewhat "
          f"too high. The run kept {drawn:,} candidates with all signs present. The counts also depend on the weights the writer "
          f"gave to these words inside the templates: they rank roughly. A count of 0 means: in a list, but no template uses the "
          f"word yet.", "",
          f"Missing words in all: **{len(rows_a)}**. Top 100:", "",
          md_table(["#", "word", "unlock alone", "with others", "templates", "real test sentences", "why / note"],
                   [[i, r["word"], r["unlock_alone"], r["unlock_with_others"], r["templates"], r["real_test_sentences"],
                     r["reason"] + (" (" + r["note"] + ")" if r["note"] else "")] for i, r in enumerate(rows_a[:100], 1)]), "",
          "## Part (b): frequent lemmas with only ONE signer", "",
          "Recording these with more people adds the most variety to the stitched sentences. Signer counts come from "
          + ("`psl_word_table.csv` (`n_signers_total`)." if st["vocabulary_mode"] == "word_table" else
             "the rule dictionary only = 1, HFAD only = 3, both = 4.") + f" One-signer lemmas in the sentence file: **{len(rows_b)}**. Top 100:", "",
          md_table(["#", "lemma", "sentences with it", "rank among all lemmas", "reason"],
                   [[i, r["lemma"], r["sentences"], r["rank_among_all_lemmas"], r["reason"]] for i, r in enumerate(rows_b[:100], 1)]), ""]
    with open(RES / "recording_list_v0.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md))

    # ------------------------------------------------------------------ the report
    full_sample = sample_lines(SENT / "psl_sentences_v0.jsonl", 60, 20261201)
    hfad_sample = sample_lines(SENT / "psl_sentences_hfad_v0.jsonl", 30, 20261201)
    fam = Counter()
    for k, v in st["by_template"].items():
        fam[k] += v
    top_t = fam.most_common(20)
    never = st["lemmas_never_used"]
    lemma_signers = vocab.lemma_signers()
    cat_of = {}
    for key, e in vocab.entries.items():
        cat_of.setdefault(e["lemma"], sorted(e["cats"])[0] if e["cats"] else "?")
    never_by_cat = Counter(cat_of.get(x, "?") for x in never)
    R = []
    A = R.append
    A("# PSL sentence writer: report (v0)")
    A("")
    A("Written by `scripts/psl_sent/sent_report.py`. Numbers come from the stats files of the two runs; the paragraphs marked "
      "*(writer's note)* are the judgement of the model that wrote the generator, not measurements.")
    A("")
    A("## 1. What was made")
    A("")
    A(md_table(["file", "what", "sentences"], [
        ["`data/sentences/psl_sentences_v0.jsonl`", f"all usable words (vocabulary: {st['vocabulary_mode']})", f"{st['n_sentences']:,}"],
        ["`data/sentences/psl_sentences_hfad_v0.jsonl`", "HFAD signs only, tokens are HFAD glosses, Urdu agreement", f"{hst['n_sentences']:,}"],
        ["`data/manifests/psl_real_sentences_test.csv`", "the real sentences (ban list)", len(ban.rows)],
        ["`data/manifests/fesf_sentence_keywords.csv`", "keyword guess for the 225 psl.org.pk sentences", kw.get("sentences", "not made")]]))
    A("")
    A("## 2. How the writer works")
    A("")
    A("1. **Words.** `sent_vocab.py` loads the vocabulary (the word table when it exists, else it builds one from the dictionary "
      "index, the HFAD index and the match table). Letters, brand names, famous people and the real sentences are left out.")
    A("2. **Word classes.** `sent_lexicon.py` sorts the words by hand into classes (family, places, foods, animals, school things, "
      "body parts, illnesses, feelings ...) and gives common words a bigger weight. This is ordinary world knowledge.")
    A("3. **Frames.** `sentences.py` has a table of verbs with what they take (eat + a food, wear + clothes, play + a game ...) and "
      "about 25 groups of hand-written sentence patterns (who is what, where things are, numbers and time, weather, health, "
      "classroom talk, family, animals, places, giving, people as objects, short phrases). Rare technical words enter through a "
      "few general frames (\"this is the X\", \"where is the X\", \"the teacher explains X\").")
    A("4. **Each pattern makes several kinds of sentence**: statement, negative, question (yes / no, what, who, when, where, why), "
      "command, want / need / should, yesterday / tomorrow.")
    A("5. **Order of the signs**: see section 6. **Function words**: 25 % of the sentences are written in the \"hfad\" style with "
      "is / am / are, ga / gi / gy, tha / thi / thy, ka / ki; the rest are bare.")
    A("6. **Coverage pass**: first every word of every class is forced into a pattern that can take it (up to 4 sentences); then "
      "sentences are drawn at random by weight, repeats are dropped (8-byte hash set), the length table is steered towards the "
      "wanted shares, and sentences equal to a real test sentence are thrown away.")
    A("7. **Streaming**: `iter_sentences(seed, vocabulary=...)` in both scripts yields sentences without end and keeps nothing in "
      "memory (repeats are possible there; the file writer removes them).")
    A("")
    A("## 3. Numbers of the full-vocabulary file")
    A("")
    A(f"- sentences: **{st['n_sentences']:,}** different lemma sequences, file size {st['file_bytes'] / 1e6:.0f} MB; "
      f"{st['n_tokens']:,} signs in all")
    A(f"- candidates drawn: {st['candidates_drawn']:,}; repeats skipped: {st['repeats_skipped']:,}; skipped because that length was "
      f"full: {st['skipped_because_length_full']:,}; length caps raised {st['length_caps_raised_times']} time(s)")
    A(f"- from the coverage pass: {st['sentences_from_the_coverage_pass']:,}")
    A(f"- by kind: {st['by_kind']}")
    A(f"- by style: {st['by_style']}")
    A("- by length: " + ", ".join(f"{k} signs: {v:,} ({st['by_length_share'][k] * 100:.1f} %)" for k, v in st["by_length"].items()))
    A(f"- vocabulary: {st['vocabulary_lemmas']:,} lemmas; used in at least one sentence: **{st['lemmas_used']:,}**; "
      f"in fewer than 3 sentences: {len(st['lemmas_in_fewer_than_3_sentences'])}; never used: **{len(never)}**")
    A(f"- rough number of different sentences the patterns can make (see `capacity` in the code; an estimate, not a count): "
      f"**{st['capacity_estimate_total']:.3g}**")
    A("")
    A("Never-used lemmas by dictionary category (full list in the stats file, key `lemmas_never_used`): "
      + ", ".join(f"{c} {n}" for c, n in never_by_cat.most_common(25)) + ".")
    A("Reasons: verbs without a hand-written frame (the largest group), adverbs and prepositions that need their own grammar, "
      "road-sign phrases and other whole-phrase labels, Urdu verb forms of HFAD that the full file does not use, and words "
      "listed in `GENERIC_EXCLUDE`.")
    A("")
    A("### The 20 patterns that made the most sentences")
    A("")
    A(md_table(["pattern", "sentences", "share"], [[k, f"{v:,}", f"{v / st['n_sentences'] * 100:.1f} %"] for k, v in top_t]))
    A("")
    A("### The 30 most frequent lemmas")
    A("")
    A(", ".join(f"{k} ({v:,})" for k, v in st["top_100_tokens"][:30]))
    A("")
    A("## 4. Numbers of the HFAD-only file")
    A("")
    A(f"- sentences: **{hst['n_sentences']:,}**; signs used: **{hst['signs_used']} of {hst['vocabulary_size']}**; never used: "
      f"{hst['signs_never_used'] or 'none'}")
    A("- by length: " + ", ".join(f"{k} signs: {v:,} ({hst['by_length_share'][k] * 100:.1f} %)" for k, v in hst["by_length"].items()))
    A(f"- by kind: {hst['by_kind']}")
    A(f"- signs in fewer than 5 sentences ({len(hst['tokens_in_fewer_than_5_sentences'])}): "
      + ", ".join(hst["tokens_in_fewer_than_5_sentences"]))
    A(f"- rough number of different sentences the patterns can make: **{hst['capacity_estimate_total']:.3g}** "
      "(dominated by the giving pattern: giver x receiver x thing)")
    A(f"- candidates drawn {hst['candidates_drawn']:,}; repeats {hst['repeats_skipped']:,}; removed as test sentences "
      f"{hst['removed_as_test_sentence']}")
    A("")
    A("## 5. Test hygiene")
    A("")
    A(f"Real sentences in the ban list: {len(ban.rows)} ({sum(1 for r in ban.rows if r['source'] == 'psl.org.pk')} psl.org.pk, "
      f"{sum(1 for r in ban.rows if r['source'] != 'psl.org.pk')} HFAD, of which {sum(1 for r in ban.rows if r['signs'])} with a sign list).")
    A("A written sentence is thrown away when (1) its sign sequence equals a real one, (2) its English, lower-cased, without "
      "punctuation and articles and with contractions spelled out, equals a real one, or (3) it has the same set of content words "
      "as a real one (catches \"You are hungry.\" against \"Are you hungry?\").")
    A("")
    A(md_table(["file", "same signs", "same English", "same words"], [
        ["full vocabulary", st["removed_as_test_sentence"].get("same_signs", 0), st["removed_as_test_sentence"].get("same_english", 0),
         st["removed_as_test_sentence"].get("same_words", 0)],
        ["HFAD only", hst["removed_as_test_sentence"].get("same_signs", 0), hst["removed_as_test_sentence"].get("same_english", 0),
         hst["removed_as_test_sentence"].get("same_words", 0)]]))
    A("")
    A("Reported, NOT acted on: written sentences that contain a real HFAD test sentence as an unbroken run of signs.")
    A("")
    rows_c = []
    for r in ban.rows:
        if r["signs"]:
            rows_c.append([r["id"], " ".join(r["signs"]), hst["generated_sentences_containing_a_real_test_sentence"].get(r["id"], 0),
                           st["generated_sentences_containing_a_real_test_sentence"].get(r["id"], 0)])
    A(md_table(["real sentence", "signs", "HFAD-only file", "full file (as lemmas)"], rows_c))
    A("")
    A("## 6. Grammar assumptions (to be checked by a fluent signer)")
    A("")
    for line in notes.get("assumptions", []):
        A("- " + line)
    A("")
    A("## 7. Sources of the grammar rules and templates")
    A("")
    for line in notes.get("sources", []):
        A("- " + line)
    A("")
    A("## 8. Quality: the writer's own read")
    A("")
    for line in notes.get("quality", []):
        A("- " + line)
    A("")
    A("## 9. 60 random sentences of the full file (seed 20261201, not chosen by hand)")
    A("")
    A(md_table(["lemmas", "English", "pattern", "style"], [[" ".join(r["lemmas"]), r["english"], r["template"], r["style"]] for r in full_sample]))
    A("")
    A("## 10. 30 random sentences of the HFAD-only file (seed 20261201)")
    A("")
    A(md_table(["HFAD glosses", "English", "pattern"], [[" ".join(r["lemmas"]), r["english"], r["template"]] for r in hfad_sample]))
    A("")
    A("## 11. Keyword file for the 225 psl.org.pk sentences")
    A("")
    if kw:
        A("`data/manifests/fesf_sentence_keywords.csv` (an automatic guess, not a transcription; see "
          "`results/psl_sent/fesf_sentence_keywords_README.md`): " + "; ".join(f"{k} = {v}" for k, v in kw.items()) + ".")
    else:
        A("Not made in this run.")
    A("")
    A("## 12. Recording list")
    A("")
    A(f"`results/psl_sent/recording_list_v0.md` and `.csv`: {len(rows_a)} missing words, {len(rows_b)} one-signer lemmas. "
      "Top 15 missing: " + ", ".join(f"{r['word']} ({r['unlock_alone']})" for r in rows_a[:15]) + ". "
      "Top 15 one-signer: " + ", ".join(f"{r['lemma']} ({r['sentences']})" for r in rows_b[:15]) + ".")
    A("")
    A("## 13. What could NOT be verified, and what was removed")
    A("")
    for line in notes.get("not_verified", []):
        A("- " + line)
    A("")
    A("## 14. Vocabulary notes of this run")
    A("")
    for line in st.get("vocabulary_notes", []):
        A("- " + line)
    A("")
    with open(RES / "sentences_report.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(R))
    print(f"missing words {len(rows_a)}, one-signer lemmas {len(rows_b)}")
    print("top missing:", [(r["word"], r["unlock_alone"]) for r in rows_a[:15]])
    print("top one-signer:", [(r["lemma"], r["sentences"]) for r in rows_b[:15]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
