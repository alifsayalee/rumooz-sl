# Rumooz learning module

Part of Rumooz (FYP, BSCS, NUST SEECS). Owner: Wania. The recogniser is in `../sign-to-text/` (Ali), the avatar
in `../text-to-sign/` (Waleed).

**What it does.** A hearing learner (a parent, a teacher) watches a real person sign a PSL word, signs it to
the camera, and the app says whether the sign was right. Signs the learner got wrong come back sooner.

**Status (13 Dec 2026).** Everything runs except the scoring of a sign. That needs the word model file
(`model.pt`), which is not in git (see "When the word model arrives"). Without it the app still shows the
lessons and reference videos, records the try, finds the body points and runs the "did they sign" checks; it
then says "recorded, not scored".

## How one try is scored

```
lesson word ──► reference video (HFAD, Lahore; the same videos the model learned from)
                     │
learner signs ──► camera clip (browser) ──► local server ──► body and hand points
                                                             (Ali's MediaPipe settings, imported from sign-to-text)
                                                                   │
                                     1. framing check   ───────────┤  "step back", "we couldn't see your hands"
                                     2. movement check  ───────────┤  "we didn't see a sign"
                                     3. word model      ───────────┤  scores for all 6,420 signs it knows
                                     4. decision        ───────────┘  pass / not sure / try again
                                                                   │
                         replay of the try with its points  ◄──────┤
                         review queue (wrong signs come back sooner) ◄┘
```

Rules the code keeps:

1. **All signs, never only the lesson's.** The try passes only if the model's first answer over all 6,420
   signs is the target. Comparing only the lesson's words would let a wrong sign pass (example in
   `scorer/decide.py`).
2. **No sign, no score.** The framing and movement checks run first. The model always names some word, even
   for someone scratching their nose.
3. **"Not sure" is an answer.** Below the cut-off (40 %, Ali's laptop-test value) the learner hears "not sure,
   try again", never right or wrong. The cut-off is to be set by measurement (`evaluation/score_tries.py`).
4. **No percentages for learners.** Pass / try again / not sure only. "Details (for testing)" shows the
   numbers to the team.
5. **The video never leaves this computer.** The browser sends the try to the local server, which takes the
   points and deletes the video at once. Only points (`data/tries/*.npz`) and one log line per try
   (`data/tries/tries.jsonl`) are kept.

## Folder layout

```
learn-to-sign/
  README.md
  setup.bat, setup_model.bat, run.bat     Windows: set up once, then start the app
  requirements.txt                        Python packages (one environment, Python 3.12)
  content/
    build_words.py   makes words.csv from files in sign-to-text (run again if the word table changes)
    words.csv        all 788 HFAD videos, each linked to the model label it teaches (generated, do not edit)
    lessons.json     units -> lessons -> words, in teaching order (edit this to change the course)
    tested.csv       words checked with our own recordings (filled from evaluation results)
  scorer/
    config.py        where every file is; each path can be moved with an environment variable
    points.py        video -> points, with sign-to-text's extractor settings (imported, not copied)
    checks.py        framing and movement checks (Ali's cut rule, imported)
    recogniser.py    the one slot for the word model: points in, word scores out
    decide.py        scores -> pass / not sure / try again
    attempt.py       one try from start to end, and its log line
  server/            FastAPI: course, reference videos, POST /api/try (127.0.0.1 only)
  web/               React + TypeScript page (Vite)
  evaluation/
    check_clips.py   run the checks over a folder of videos and count
    score_tries.py   score labelled test tries at every cut-off
  results/           numbers made by the evaluation scripts
  tests/             Python tests (pytest); web tests: cd web, npm test
```

## Set up and run (Windows)

Needs Python 3.12 (`py` launcher), Node.js, and this repository checked out (the code imports files from
`../sign-to-text/`).

1. Double-click `setup.bat`. It makes `.venv`, installs `requirements.txt`, downloads the MediaPipe model
   (and checks it is the exact file the training used), downloads the 788 HFAD videos (330 MB) with Waleed's
   `prepare_hfad.py`, builds the page and runs the tests.
2. Double-click `run.bat`. The browser opens at http://127.0.0.1:8765.

Developing the page: keep `run.bat` running, then in `web/` run `npm run dev` and open
http://localhost:5174 (changes show at once; `/api` goes to the Python server).

## When the word model arrives

1. Put Ali's file at `learn-to-sign/models/model.pt` (the folder is git-ignored). It must be
   `H5_MIX_front_ALL_27658/model.pt` (`../sign-to-text/docs/ml/PSL_SENTENCE_PLAN.md`, Addendum 78).
2. Double-click `setup_model.bat`. It makes a second small environment with CPU torch (the model's side) and
   runs `tests/test_real_predictor.py`.
3. Restart `run.bat`. The status line no longer says the model is missing.

Nothing in the model or in Ali's `scripts/demo/word_predictor.py` is changed: the server starts that script
and talks to it one line at a time, as his laptop test does.

## What is measured

All on 13 Dec 2026, in a Linux container, with the files named here.

| What | Result |
|---|---|
| Lesson words | 788 HFAD videos; 766 link to a model label (the rest: 13 sentences, 8 names, "me"). 45 signs have an HFAD video and were in Ali's test on 8 people the model never saw (93.2 % top-1 over 79 words, Addendum 78). |
| "Did they sign" checks on real signs | All 788 HFAD videos pass (`results/checks/`). They are clean studio clips that start and end at rest, so this shows the checks do not block real signing; it does not show how they do on learners at home. |
| Checks on made-up non-signs | 60 of 60 stopped (30 clips of a person standing still, 30 with the hands held up and frozen). These are easy cases; real non-signs are not measured yet. |
| Browser video format | 20 HFAD videos re-encoded as webm (what the browser records): 20 of 20 pass. |
| Full chain in a real browser | Chromium with a camera playing an HFAD video: record, upload, points, checks, verdict, replay with points. No page errors. |
| Word model slot | Ali's real `word_predictor.py`, started through `scorer/recogniser.py` with a model file of random weights and the real 6,420-sign list: starts in 1.1 s, answers one try in 70 ms. Random weights: the answers mean nothing; this checks the connection only. |
| MediaPipe version | mediapipe 1.2.3 and 1.4.0 give exactly the same points on 8 HFAD videos (largest difference 0). |
| Speed of reading the points | about 45 ms per frame on a CPU, so a 3-second try waits about 3 s for its answer. Turning off the face blendshapes and body mask gives the same points but is only about 5 % faster, so the training settings are kept. |
| Tests | 31 Python tests pass (1 more runs only where torch is installed); 6 web tests pass. |

## What is not measured yet, and how to measure it

These numbers decide whether a word counts as tested and what the "not sure" cut-off is.

1. **Real signs by new people.** At least 3 people who are not in the training data (team, friends) copy
   the lesson videos with the app, 2 tries per word. Open the page as http://127.0.0.1:8765/?test=sign so
   every try is saved as "a real sign of the word shown".
2. **Real non-signs.** The same people, page opened as http://127.0.0.1:8765/?test=non_sign, about 10 tries
   each: hands resting, scratching the face, fixing hair or glasses, waving, talking, holding a phone, a
   different sign than the one shown.
3. **Score them.** With the model installed: `.venv\Scripts\python -m evaluation.score_tries`. It writes a
   table of real signs passed and non-signs wrongly passed at every cut-off. Choose the cut-off on some of the
   people and report the numbers on the others.
4. **Mark words.** A word that passes for the new people goes into `content/tested.csv` with the date,
   people and counts; the app then shows it as checked with our recordings.
5. **Human agreement (later).** Two or three PSL users rate about 20 % of the test tries; first their
   agreement with each other is reported, then the app's agreement with them.

Also not tried yet: a left-handed signer; a real webcam (the browser test used a recorded video as the camera).

## Sources and credits

- Sign videos: HFAD, Hamza Foundation Academy for the Deaf, Lahore, `pk-hfad-1`, CC BY 4.0, from
  https://github.com/sign-language-translator/sign-language-datasets. Credit it wherever the videos are shown.
- HFAD notes (`../text-to-sign/backend/hfad/README.md`): partly signed Urdu (signs for "am", "are"; kept out
  of lessons); one sign can carry several words (`not` = no / not / green / leaf); Lahore variant.
- Lesson order: beginner sign-language courses (BSL Level 1, Signing Naturally, the ISLRTC basic course) start
  with meeting people and introductions; studies with parents of deaf children organise lessons around daily
  routines. HFAD has no video for salaam or thank you, so Unit 1 uses you, I, name, what, who, friend.
- Feedback design: feedback after the try, not during it; the learner's own replay beside the teacher; slow
  motion and replay; pass / try again / not sure without numbers.
