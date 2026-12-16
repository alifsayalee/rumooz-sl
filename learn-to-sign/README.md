# Rumooz learn-to-sign module

Part of Rumooz (FYP, BSCS, NUST SEECS). Owner: Wania. The recogniser is in `../sign-to-text/` (Ali), the avatar
in `../text-to-sign/` (Waleed).

**What it does.** A hearing learner (a parent, a teacher) watches a real person sign a PSL word, signs it to
the camera, and the app says whether the sign was right. Signs the learner got wrong come back sooner.

**Status (16 Dec 2026): finished as a stand-alone module.** The beginner course: 11 chapters, 28 levels, 121 signs in all
(`content/lessons.json`, made by `backend/scripts/build_lessons.py`). Each sign is one screen, teacher beside camera;
each level ends with its checked signs again from memory, and missed signs come back in review. A live coach on the
camera says how to sit before each try. The teacher is the HFAD video or Waleed's avatar (see "The avatar"). Ali's
word model ships with the repo (`models/model.pt`), so a fresh clone scores tries after `setup.bat` and
`setup_model.bat`. The same server also gives the Rumooz dashboard its sign-to-text page (`../README.md`).

**Documents** (all in this folder, nothing outside the repo is needed):
[`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) the whole module in plain words, [`docs/SRS.md`](docs/SRS.md) requirements, [`docs/SDS.md`](docs/SDS.md) design,
[`docs/TEST.md`](docs/TEST.md) test plan, cases, results and the requirement-to-test table,
[`results/SUMMARY.md`](results/SUMMARY.md) the latest run of every test.

## How one try is scored

![One try: video and camera in, checks, model, decision, feedback, review](readme/learn-to-sign-diagram.svg)

The reference video (HFAD, Lahore) and the learner's camera clip both come in. The clip becomes body and hand points. Framing and movement checks run first. Only a clip that passes them is given to the word model, which scores all 6,420 signs. The decision is pass, not sure, or try again. Feedback shows that beside the teacher's video and the learner's own replay. A miss comes back sooner in review.

Rules the code keeps:

1. **All signs, never only the lesson's.** The try passes only if the model's first answer over all 6,420
   signs is the target. Comparing only the lesson's words would let a wrong sign pass (example in
   `backend/scorer/decide.py`).
2. **No sign, no score.** The framing and movement checks run first. The model always names some word, even
   for someone scratching their nose.
3. **"Not sure" is an answer.** Below the cut-off (40 %, Ali's laptop-test value) the learner hears "not sure,
   try again", never right or wrong. The cut-off is to be set by measurement (`backend/evaluation/score_tries.py`).
4. **No percentages, no method on screen.** Pass / try again / not sure only. A word the app does not grade
   (`results/word_evidence.csv`, or not in the model's list) is copied along with the teacher, the camera on as a
   mirror, then Next: nothing is recorded or judged, and the learner is not asked to judge it either. Recall from
   memory at the end of a level uses only the checked signs. The numbers are shown only in a test session or with
   `?examiner`.
5. **Sit like the teacher, sign without the waiting.** The recogniser learned from people filmed head to waist in
   short clips. Before a try, a live coach in the browser (MediaPipe, the server's own model file) asks the learner
   to move back until the elbows are in the picture; after a try that is not a pass, a learner who sat too close is
   told so. A try is cut to the sign (Ali's `segment_sign`) before the model reads it. Both measured: "Framing and rest".
6. **The video never leaves this computer.** The browser sends the try to the local server, which takes the
   points and deletes the video at once. Only points (`data/tries/*.npz`) and one log line per try
   (`data/tries/tries.jsonl`) are kept.

## Folder layout

```
learn-to-sign/
  README.md
  setup.bat, setup_model.bat, run.bat   Windows: set up once, then start the app
  run_tests.bat                         run every test and write results/SUMMARY.md
  backend/                              Python (FastAPI), one environment: .venv
    requirements.txt
    server/        app.py: course, reference videos, POST /api/try, POST /api/recognise (sign to text), pages
                   /, /learn, /sign-to-text, /text-to-sign (127.0.0.1 only); course.py: lessons + evidence
    scorer/
      config.py      where every file is; each path can be moved with an environment variable
      points.py      video -> points, with sign-to-text's extractor settings (imported, not copied)
      checks.py      framing and movement checks (Ali's cut rule, imported)
      recogniser.py  the one slot for the word model: points in, word scores out
      decide.py      scores -> pass / not sure / try again
      attempt.py     one try from start to end, and its log line
    evaluation/
      check_clips.py run the checks over a folder of videos and count
      score_tries.py score labelled test tries at every cut-off
      avatar_record.mjs  record Waleed's avatar signing each word (frames at 25 fps)
      avatar_scores.py   show those recordings to the checks and the word model
    scripts/
      build_words.py makes content/words.csv from files in sign-to-text (run again if the word table changes)
    tests/         Python tests (pytest, ids UT- IT- ST-) and make_report.py
  frontend/                             React + TypeScript page (Vite); tests: cd frontend, npm test
  content/
    lessons.json   units -> lessons -> words, in teaching order (edit this to change the course)
    words.csv      all 788 HFAD videos, each linked to the model label it teaches (generated, do not edit)
    tested.csv     words checked with our own recordings (filled from evaluation results)
  results/
    SUMMARY.md     every test id, pass or fail, and the three unseen-people numbers
  readme/          the diagram of one try
  docs/            SRS.md, SDS.md, TEST.md: requirements, design, tests (with the requirement-to-test table)

Only on the laptop (git-ignored): .venv, .venv-model, data/, research/
```

## Set up and run (Windows)

Needs Python 3.12 or 3.13 (`py` launcher), Node.js, and this repository checked out (the code imports files
from `../sign-to-text/`).

1. Double-click `setup.bat`. It makes `.venv`, installs `backend/requirements.txt`, downloads the MediaPipe model
   (and checks it is the exact file the training used), downloads the 788 HFAD videos (330 MB) with Waleed's
   `prepare_hfad.py`, builds the page and runs the tests.
2. Double-click `run.bat`. The browser opens at http://127.0.0.1:8765.

Developing the page: keep `run.bat` running, then in `frontend/` run `npm run dev` and open
http://localhost:5174 (changes show at once; `/api` goes to the Python server).

## The word model

1. The model comes with the repo: `learn-to-sign/models/model.pt` is Ali's `H5_MIX_front_ALL_27658/model.pt`
   (`../sign-to-text/docs/ml/PSL_SENTENCE_PLAN.md`, Addendum 78; 27 MB, 6,420 signs, sha256 starts 690b2208).
2. Double-click `setup_model.bat`. It makes a second small environment with CPU torch (the model's side) and
   runs `backend/tests/test_real_predictor.py`.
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
| Word model slot | Ali's real `word_predictor.py`, started through `backend/scorer/recogniser.py` with a model file of random weights and the real 6,420-sign list: starts in 1.1 s, answers one try in 70 ms. Random weights: the answers mean nothing; this checks the connection only. |
| MediaPipe version | mediapipe 1.2.3 and 1.4.0 give exactly the same points on 8 HFAD videos (largest difference 0). |
| Speed of reading the points | about 45 ms per frame on a CPU, so a 3-second try waits about 3 s for its answer. Turning off the face blendshapes and body mask gives the same points but is only about 5 % faster, so the training settings are kept. |
| Tests | `results/SUMMARY.md` (run `run_tests.bat`). |
| Scorer on 8 people the model never saw | `results/SUMMARY.md` and `content/tested.csv`. The demo lessons show only the words that passed. |

## Framing and rest (16 Dec 2026)

Wania's first webcam tries, sitting close to a laptop, came back "not sure". Two causes were measured on HFAD
videos with the word model (only the change counts: the app model has seen these signers):

| Experiment | Result |
|---|---|
| 40 graded words, as is / top 75% kept (elbows out) / top 55% kept (shoulders at the edge, like a learner close to a laptop) | pass 40/40, 34/40, 12/40 (`results/framing_ablation.jsonl`, `evaluation/framing_ablation.py`) |
| One sign ("you") with 3.5 s of rest before and 3 s after, whole / cut to the sign | "prostrate" 80% / "you" 100%; a 6 s try sent to the server now passes at 100% |
| 40 graded words, with 2 s of rest added on each side, whole / cut | pass 31/40 / 40/40; the same words without added rest pass 40/40 whole and cut, so cutting costs nothing (`results/rest_ablation.jsonl`, `evaluation/rest_ablation.py`) |
| Where HFAD signers sit (20 videos, at rest) | shoulders at 57% of the height, elbows at 93%, wrists below the picture, shoulders 32% of the width apart: the coach's rules (`frontend/src/lib/coach.ts`) |

## The avatar

The teacher panel shows a Video / Avatar switch when Waleed's avatar is set up on the laptop (Video by default:
the avatar's form of a sign can differ from HFAD's, see `docs/SDS.md` 5.6), and words with no
HFAD video (hello, thank you, yes, please, eat, drink...) appear in the lessons only then. Nothing is copied: the
page imports his player from `../text-to-sign/frontend/src`, and the server serves his `frontend/public/avatar` and
`data/clips_v4`, `data/clips_v4_miko`, `data/hfad/clips` folders. To set it up, unzip `clips_v4.zip` and
`hfad_clips.zip` from the team Drive into those folders (text-to-sign/README.md, "Get the data") and restart run.bat.

## What is still not measured

The three numbers in `results/SUMMARY.md` use the 853 signs of the 8 people Ali held out of training, scored by this
module at the 40% cutoff. A wrong sign is one of those signs asked as a different word. A non-sign is that person's
first frame held still. Everyday movements were added on 16 Dec: 23 by Wania at her laptop webcam, 0 passed
(`results/score_tries.md`, `docs/TEST.md` section 3). Correct signs at a webcam by a PSL signer are not measured yet.
Record them with `?test=sign&person=NAME` and `?test=non_sign&person=NAME` (one name per person, so results are
reported per person), then `.venv\Scripts\python -m evaluation.score_tries --cut 60`.

Avatar signs shown to the word model: get Waleed's clips (`clips_v4.zip` from the team drive, unzipped to
`text-to-sign/data/clips_v4`), run `npm install` in `text-to-sign/frontend` and in `text-to-sign/tests/system`, then
`npx playwright install chromium` and, from `text-to-sign/tests/system`,
`node ..\..\..\learn-to-sign\backend\evaluation\avatar_record.mjs`. Then, from `learn-to-sign/backend`,
`..\.venv\Scripts\python -m evaluation.avatar_scores` writes `results/avatar_recogniser.md` and `.csv` (verdicts at
the app's cut-off and at 60%). The recording page gets a light plain background; MediaPipe finds no body on Jensen's
black one.

Also not tried yet: two or three PSL users rating the same tries; a left-handed signer.

## Sources and credits

- Sign videos: HFAD, Hamza Foundation Academy for the Deaf, Lahore, `pk-hfad-1`, CC BY 4.0, from
  https://github.com/sign-language-translator/sign-language-datasets. Credit it wherever the videos are shown.
- HFAD notes (`../text-to-sign/backend/hfad/README.md`): partly signed Urdu (signs for "am", "are"; kept out
  of lessons); one sign can carry several words (`not` = no / not / green / leaf); Lahore variant.
- Lesson order: beginner sign-language courses (BSL Level 1, Signing Naturally, the ISLRTC basic course) start
  with meeting people and introductions; studies with parents of deaf children organise lessons around daily
  routines. HFAD has no video for salaam or thank you, so Unit 1 uses you, I, name, what, who, friend.
- Look (branch `design-v3`; sources in the Claude Doc "Learn-to-sign: design plan"): one picture, a band of hand-drawn
  people (Open Peeps by Pablo Stanley, CC0, `frontend/src/assets/peeps/README.md`); a warm cream page, near-black
  text and one dark rounded button per screen (Headspace's style); pastels only as surfaces (the band's own fills);
  levels one chapter at a time, the next one marked (game level-select screens). Fonts: Inter
  and Noto Nastaliq Urdu, OFL 1.1.
- Feedback design: feedback after the try, not during it; the learner's own replay beside the teacher; slow
  motion and replay; pass / try again / not sure without numbers.
