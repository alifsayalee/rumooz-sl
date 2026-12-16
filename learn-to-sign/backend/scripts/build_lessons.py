r"""Writes content/lessons.json: Level 1 of the course (abstract and method, "Lesson order" and "Levels").

    python -m scripts.build_lessons        (from learn-to-sign/backend)

Units follow what a hearing parent or teacher needs first (beginner courses open with meeting people; family
courses build on daily routines). A lesson has at most 5 new signs. The first lesson uses the signs with the
strongest evidence, so a beginner's first tries are the ones most likely to work. A word with an HFAD video is
named by its HFAD gloss (content/words.csv); a word only Waleed's avatar can show is "avatar:<word>", and is
shown only on a computer where the avatar is set up (results/watch_only_coverage.csv lists the words checked
to have an avatar clip). Whether a word gets a verdict is not decided here: results/word_evidence.csv does.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

LEARNING = Path(__file__).resolve().parents[2]

AVATAR_WORDS = {      # word -> Urdu, roman Urdu (psl.org.pk signs, played by the avatar)
    "hello": ("ہیلو", "hello"), "thank you": ("شکریہ", "shukriya"), "yes": ("ہاں", "haan"),
    "please": ("مہربانی", "meherbani"), "baby": ("بچہ", "bacha"), "eat": ("کھانا", "khana"),
    "drink": ("پینا", "peena"), "sit": ("بیٹھیں", "baithein"), "yesterday": ("گزشتہ کل", "guzishta kal"),
    "two": ("دو", "do"), "three": ("تین", "teen"),
}

# unit title, goal, lessons (title, words); a word is an HFAD word (as the learner reads it) or an avatar word
LEVEL_1 = [
    ("Meeting people", "Greet someone and ask who they are.", [
        ("Hello", ["hello", "you", "good", "thank you", "yes"]),
        ("Who are you?", ["who", "what", "name", "we", "no"]),
        ("People you meet", ["friend", "teacher", "student", "welcome", "please"])]),
    ("Family", "Name the people at home.", [
        ("Parents", ["mother", "papa", "brother", "sister"]),
        ("Husband and wife", ["wife", "husband", "family", "baby"]),
        ("Children", ["daughter", "son", "boy", "girl"])]),
    ("Mealtime", "Name food and drink at the table.", [
        ("At the table", ["eat", "drink", "milk", "rice", "roti"]),
        ("In the kitchen", ["bread", "egg", "sugar", "salt", "tea"]),
        ("Fruit", ["apple", "banana", "mango", "grape", "juice"])]),
    ("Colours", "Say what colour something is.", [
        ("First colours", ["color", "red", "blue", "yellow", "pink"]),
        ("Light and dark", ["black", "white", "brown", "grey", "purple"])]),
    ("Feelings and health", "Say how you feel and ask for help.", [
        ("How do you feel?", ["happy", "sad", "angry", "worry", "ill"]),
        ("At the doctor", ["ache", "doctor", "hospital", "medicine"])]),
    ("School", "Talk about the school day.", [
        ("In class", ["school", "book", "pen", "pencil", "bag"]),
        ("School life", ["classroom", "play", "examination"])]),
    ("Doing things", "Ask someone to come, go, look and help.", [
        ("Help me", ["see", "help", "find", "use", "work"]),
        ("Come and go", ["come", "go", "sit", "give", "wake"]),
        ("Try it", ["try", "make"])]),
    ("Describing", "Say what something is like.", [
        ("Easy or difficult?", ["new", "easy", "difficult", "wrong", "beautiful"]),
        ("Hot or cold?", ["hot", "cold"])]),
    ("Around us", "Name places and animals near home.", [
        ("Places", ["house", "mosque", "market", "shop", "road"]),
        ("Town and country", ["garden", "city", "village", "zoo"]),
        ("Animals", ["cat", "dog", "cow"])]),
    ("Time", "Say when something happens.", [
        ("Day and night", ["day", "night", "evening", "today", "tomorrow"]),
        ("Weeks and years", ["week", "month", "year", "yesterday"]),
        ("Days of the week", ["sunday", "friday"])]),
    ("Numbers", "Count from one to ten.", [
        ("One to five", ["one", "two", "three", "four", "five"]),
        ("Six to ten", ["six", "seven", "eight", "nine", "ten"])]),
]
# HFAD sentences to watch at the end of a lesson (lesson title -> glosses)
WATCH = {"Who are you?": ["aap-ka-nam-kya(what)-hy"], "Come and go": ["tm-aao", "hm(we)-jaein-gy"],
         "Help me": ["apna(zati)-kam-kro"]}
# the learner's word -> HFAD gloss where the plain word is not the gloss's own word
HFAD_NAME = {"you": "aap", "no": "not", "see": "dekhein", "come": "aaein", "go": "jaein", "happy": "happiness",
             "sad": "unhappy", "angry": "angry(displeased)", "doctor": "doctor(physician)", "medicine": "medication",
             "welcome": "welcome(reception)", "bag": "bag(noun)", "play": "play(sports)",
             "one": "1", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}


def plain(word: str) -> str:
    return re.sub(r"\s*(\[[^\]]*\]|#\d+)", "", word).strip().lower()


def main() -> int:
    words = {r["gloss"]: r for r in csv.DictReader(open(LEARNING / "content" / "words.csv", encoding="utf-8"))}
    by_word = {}
    for g, r in words.items():
        by_word.setdefault(plain(r["word"]), g)
    avatar_ok = {r["word"] for r in csv.DictReader(open(LEARNING / "results" / "watch_only_coverage.csv", encoding="utf-8"))
                 if r["avatar_clip"] == "yes"}
    units, missing = [], []
    for n, (title, goal, lessons) in enumerate(LEVEL_1, 1):
        out = []
        for k, (ltitle, ws) in enumerate(lessons, 1):
            glosses = []
            for w in ws:
                g = HFAD_NAME.get(w) or by_word.get(w)
                if g in words and words[g]["model_label"]:
                    glosses.append(g)
                elif w in AVATAR_WORDS and w in avatar_ok:
                    glosses.append(f"avatar:{w}")
                else:
                    missing.append(w)
            out.append({"id": f"u{n}-{k}", "title": ltitle, "words": glosses, "watch": WATCH.get(ltitle, [])})
        units.append({"id": f"u{n}", "title": title, "goal": goal, "lessons": out})
    if missing:
        raise SystemExit(f"no HFAD video with a model label and no checked avatar clip: {missing}")
    plan = {"level": 1,
            "status": "Level 1 (abstract and method: Lesson order, Levels). Built by backend/scripts/build_lessons.py.",
            "avatar_words": {w: {"urdu": u, "roman_urdu": r} for w, (u, r) in AVATAR_WORDS.items()},
            "units": units}
    (LEARNING / "content" / "lessons.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    n_words = sum(len(l["words"]) for u in units for l in u["lessons"])
    print(f"{len(units)} units, {sum(len(u['lessons']) for u in units)} lessons, {n_words} signs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
