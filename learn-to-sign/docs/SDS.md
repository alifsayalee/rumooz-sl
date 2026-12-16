# Learn-to-sign: Software Design Specification

Rumooz (FYDP, BSCS, NUST SEECS), learn-to-sign module. Owner: Wania. Version 1.0, 16 Dec 2026, frozen with the
repository tag `v1.0-mid-defense`. Requirements: [`SRS.md`](SRS.md). Tests: [`TEST.md`](TEST.md).

## 1. Architecture

Three parts on the learner's laptop: a web page in the browser, a local Python server, and a separate process that
runs the word model. The page never talks to the internet during a lesson; the server listens on 127.0.0.1 only.

```mermaid
flowchart LR
  subgraph Browser["Browser: React + TypeScript page (frontend/)"]
    UI["Levels, lesson screens, review"]
    Coach["Live framing coach<br/>(MediaPipe in the browser)"]
    Rec["Recorder (MediaRecorder)"]
    Store["localStorage:<br/>progress + review boxes"]
  end
  subgraph Server["Local server: FastAPI (backend/server/app.py)"]
    API["/api/course, /api/video, /api/try,<br/>/api/recognise, /api/status"]
    Pipe["Try pipeline (backend/scorer/):<br/>points -> checks -> cut -> model -> decide"]
    Course["course.py: lessons.json + words.csv<br/>+ word_evidence.csv"]
  end
  Model["Word model process (.venv-model, CPU torch):<br/>Ali's word_predictor.py + model.pt"]
  STT["../sign-to-text: extractor settings,<br/>segment_sign, same_sign.json"]
  T2S["../text-to-sign: HFAD videos,<br/>avatar player and clips"]
  UI --> API
  Rec -->|"one try (webm)"| API
  API --> Pipe
  API --> Course
  Pipe -->|"points, one line of JSON"| Model
  Model -->|"6,420 shares"| Pipe
  Pipe -.imports.-> STT
  Course -.reads.-> T2S
  UI -.imports at build.-> T2S
```

Why this shape:

- **Local, not cloud** (NFR-01, NFR-02): the try is video of a person; keeping it on the laptop removes the privacy
  question, and the model is small enough for a CPU.
- **The model in its own process**: Ali's model needs torch; the server needs MediaPipe and FastAPI. Two small
  environments (`.venv`, `.venv-model`) keep the versions Ali trained with, and the server talks to his unchanged
  `word_predictor.py` one line at a time, the way his laptop test does. A crash there becomes a message (NFR-08).
- **Import, never copy** (NFR-09): the point extractor settings, the sign cut and the same-sign groups come from
  `../sign-to-text`, the avatar from `../text-to-sign`, so their fixes arrive with `git pull`.

## 2. Components

### 2.1 Server (`backend/`)

| File | Responsibility | Requirements |
|---|---|---|
| `scorer/config.py` | Where every file is; each path can be moved with an environment variable (`LEARN_WORD_MODEL`, `LEARN_TASK_MODEL`, `LEARN_HFAD_VIDEOS`, `LEARN_TRIES_DIR`, ...) | NFR-09 |
| `scorer/points.py` | Video to points with sign-to-text's MediaPipe Holistic settings and the exact `.task` file used in training (sha256 checked by `setup.bat`) | FR-05 |
| `scorer/checks.py` | Framing check (at least 8 frames, shoulders in at least half the frames, a hand in at least 6 frames, at most 10 s) and movement check (a hand rose from rest and came down, Ali's rule, heights in shoulder widths); `too_close()` names "elbows out of the picture" | FR-06 |
| `scorer/cut.py` | `sign_part()`: keep only the frames of the sign (`segment_sign`, `repeats=False`) | FR-07 |
| `scorer/recogniser.py` | The one slot for the word model: starts the model process, sends points, reads shares; reports a missing or dead model | FR-08, FR-14, NFR-08 |
| `scorer/decide.py` | Shares to verdict: pass / not sure / try again over all 6,420 signs, same-sign groups merged | FR-08 |
| `scorer/attempt.py` | One try end to end, and its log line; `recognise()` for sign to text | FR-05 to FR-08, FR-15, FR-17 |
| `server/course.py` | The course the page sees: `lessons.json` + `words.csv` + `word_evidence.csv`; which words are checked | FR-01, FR-02, FR-10 |
| `server/app.py` | HTTP API, the built page, Waleed's avatar files | all |
| `evaluation/score_tries.py` | Labelled test tries at every cut-off, per person, Wilson 95 % intervals | FR-16 |
| `evaluation/framing_ablation.py`, `rest_ablation.py`, `check_clips.py`, `avatar_scores.py` | The measurements behind the coach, the cut and the avatar notes | evidence |
| `scripts/build_lessons.py`, `build_words.py` | Make `content/lessons.json` and `content/words.csv` | FR-01, FR-02 |

### 2.2 Page (`frontend/src/`)

| File | Responsibility | Requirements |
|---|---|---|
| `Root.tsx` | Which page: dashboard `/`, `/learn` (and every test session), `/sign-to-text`, `/text-to-sign` | FR-17 |
| `App.tsx`, `Welcome.tsx`, `Levels.tsx`, `lib/levels.ts` | Welcome, chapters and numbered levels; all open, the next one marked | FR-01 |
| `Lesson.tsx`, `LessonShell.tsx`, `ProgressBar.tsx` | One level: its steps, close, progress, mirror switch; "Level N done" | FR-01, FR-03 |
| `SignPractice.tsx` | One sign: checked words record and get feedback; other words go to `PractiseAlong` | FR-05, FR-09, FR-10 |
| `Recorder.tsx`, `lib/coach.ts`, `lib/useCoach.ts` | Camera, live coach, countdown, recording (stops by itself after 6 s; the server refuses more than 10 s) | FR-04, FR-05 |
| `Feedback.tsx` | Verdict bar, teacher beside own replay; `PractiseAlong` (camera as a mirror, Next); examiner view | FR-09, FR-10, FR-15 |
| `Teacher.tsx`, `SignVideo.tsx`, `AvatarTeacher.tsx`, `lib/teacherPrefs.ts` | HFAD video (slow, replay) or Waleed's avatar | FR-02 |
| `Recall.tsx` | Checked signs again from memory, shuffled | FR-11 |
| `Review.tsx`, `lib/review.ts`, `lib/store.ts` | Leitner boxes in localStorage | FR-12, FR-13 |
| `StatusBar.tsx` | "Word model missing: recorded, not scored" | FR-14 |
| `Dashboard.tsx`, `SignToText.tsx`, `TextToSign.tsx` | The Rumooz dashboard and the two other modules' pages | FR-17 |

## 3. Data design

| Data | Where | Content |
|---|---|---|
| Course | `content/lessons.json` (made by `build_lessons.py`) | `units[] -> lessons[] {id, title, words[], watch[]}`; a word is an HFAD gloss, or `avatar:<word>` for a word only the avatar shows |
| Word table | `content/words.csv` (generated) | `gloss, video, word, meanings, urdu, roman_urdu, kind, pos, model_label, people_in_training, in_unseen_people_test, videos_for_label` for all 788 HFAD videos |
| Evidence | `results/word_evidence.csv` | per model label: tries and passes by people the model never saw, Wilson range, confusions, and `grading_40` / `grading_60` on or off with the reason |
| Same sign | `../sign-to-text/configs/demo/same_sign.json` | groups of labels that are one sign (father / papa), shown by the group's word |
| Try log | `data/tries/tries.jsonl` (laptop only) | one JSON line per try: time, word, session, person, verdict, checks, top answers, timings, cut-off, points file |
| Try points | `data/tries/*.npz` (laptop only) | `xy75` (frames x 75 points x 2), visibility, times, fps, size; `*.sign.npz` is the cut |
| Progress | browser `localStorage` `rumooz-learning-v1` | `{lessonsDone: [...], deck: {gloss: {box, due, passes, tries}}}` |
| Settings | browser `localStorage` | mirror on or off, teacher video or avatar |

## 4. Interface design (HTTP, 127.0.0.1:8765)

| Method and path | In | Out |
|---|---|---|
| `GET /api/status` | | word model state (`ready`, `missing_model`, ...), sign count, MediaPipe file present, reference videos present, cut-off, avatar present |
| `GET /api/course` | | units, lessons, words with Urdu, video link, `graded`, avatar flag |
| `GET /api/video/{gloss}` | a gloss from `words.csv` only | the HFAD mp4 (404 for any other name: no paths from the request) |
| `GET /api/landmark-model` | | the MediaPipe `.task` file for the browser coach |
| `POST /api/try` | form: `gloss`, `video` (webm or mp4, at most 30 MB), `session`, `person` | verdict, message, checks, top answers, decision, overlay points, timings |
| `POST /api/recognise` | form: `video` | `word` / `not_sure` / `no_sign` with the word in English and Urdu and the top five |
| `GET /api/recognise/words` | | Ali's demo words (`recommended.json`) as suggestions |
| `GET /api/links` | | the shared text-to-sign link, when `share_rumooz.bat` made one |
| `/`, `/learn`, `/sign-to-text`, `/text-to-sign` | | the built page (`frontend/dist`) |
| `/avatar`, `/clips_v4`, `/clips_v4_miko`, `/clips_hfad` | | Waleed's avatar and clips, read from `../text-to-sign` |

## 5. Behaviour

### 5.1 One try

```mermaid
sequenceDiagram
  participant L as Learner (page)
  participant S as Server
  participant M as Word model process
  L->>L: coach: placed like the training videos?
  L->>S: POST /api/try (word, video)
  S->>S: video -> points (MediaPipe), video deleted
  S->>S: framing + movement checks
  alt checks fail
    S-->>L: no sign + what to fix (e.g. sat too close)
  else checks pass
    S->>S: cut to the sign
    S->>M: points (one JSON line)
    M-->>S: shares for 6,420 signs
    S->>S: decide at the cut-off, log line
    S-->>L: pass / try again / not sure
  end
  L->>L: feedback bar, replay beside teacher, review box updated
```

### 5.2 Decision rule (FR-08)

First answer over all 6,420 signs (same-sign groups added together) = target and share >= cut-off: **pass**.
First answer below the cut-off: **not sure** (no verdict). First answer another sign at or above the cut-off:
**try again**. The shares are never cut down to the lesson's words: with "water" asked and "milk" signed, milk 70 %,
tea 10 %, water 8 % would make water first among lesson words and pass a wrong sign (`scorer/decide.py`).

### 5.3 Which words are checked (FR-10)

From Ali's held-out tests (people the model never saw), per model label at the cut-off: grading is off when the
Wilson 95 % upper bound of the pass rate is under 80 % ("rejects its correct signs") or when other signs were
taken for it two or more times ("confused"). At 40 %: 632 of 754 labels on (`results/word_evidence_summary.json`);
in the course (28 levels), 88 of the 121 lesson words are checked. Unchecked words use `PractiseAlong`: teacher plus the camera as a
mirror, then Next. The learner is never asked to judge their own sign.

### 5.4 Review (FR-12)

Five Leitner boxes, review gaps 0, 1, 3, 7, 16 days. Pass: up one box (a first pass stays in box 1). Try again: box
1. Not sure and no sign: unchanged, because the module could not tell.

### 5.5 Live coach (FR-04)

Rules measured on 20 HFAD teacher videos at rest: shoulders at 57 % of the picture height, elbows at 93 %, wrists
below the picture, shoulders 32 % of the width apart. The coach asks, in order: be in the picture, shoulders in,
elbows in, not too far, centred, hands down; then "press Record". The framing ablation shows why: the same 40 HFAD
signs pass 40/40 as filmed, 34/40 with the elbows cut off, 12/40 framed like a learner too close to a laptop.

### 5.6 Sign variants and the avatar

A PSL word can have more than one form. "new" is two-handed in the HFAD (Lahore) video and one-handed in the PSL
dictionary (psl.org.pk) clip that Waleed's avatar is built from. The word model learns a word under one label from
all its training signers (17 people for "new", `content/words.csv` column `people_in_training`), so a form that
signers in its training used can pass, and a form none of them used is not expected to. All accuracy figures here
are on human signers; avatar signs shown to the model (`evaluation/avatar_scores.py`) are not measured yet.
So the teacher is the HFAD video by default, and the avatar is an extra view the learner can switch to.

## 6. User interface

Screens: Welcome, Levels (one chapter at a time; next / open / done), Level (one sign per screen, the action in a
bottom bar), Level done, Review. One main button per screen, verdicts in words, no percentages (NFR-07). Look: a
band of hand-drawn people (Open Peeps, CC0), a cream page (#faf8f5), near-black text (#1d1d1f), pastel surfaces
only, Inter and Noto Nastaliq Urdu. Level select follows game level screens; one picture and one dark rounded
button per screen follow Headspace; feedback after the try with the learner's own replay beside the teacher.

## 7. Deployment

`setup.bat` (once): `.venv`, requirements, MediaPipe file with its sha256 check, 788 HFAD videos (330 MB), page
build, tests. `setup_model.bat` (once): `.venv-model` with CPU torch, real-model test. `run.bat`: server at
http://127.0.0.1:8765. For the whole of Rumooz: `setup_rumooz.bat`, `start_rumooz.bat`, optional
`share_rumooz.bat` (Cloudflare Quick Tunnel) at the repository root. `run_tests.bat` runs every test and writes
`results/SUMMARY.md`.

## 8. Design decisions and alternatives

| Decision | Alternative rejected | Why |
|---|---|---|
| Judge with Ali's full-vocabulary model | Compare the learner's points with the teacher's (distance) | A distance has no tested threshold for "right"; the model has held-out results on people it never saw |
| Pass only on the first answer over all signs | Rank among the lesson's words | Lesson-only ranking passes wrong signs (5.2) |
| "Not sure" below the cut-off | Always give right or wrong | A wrong "wrong" discourages a learner; the module says so when it cannot tell |
| Check only words with evidence | Check every word | Words the model rejects or confuses would give learners false verdicts |
| No self-rating on unchecked words | "Do they match?" | A learner with no PSL cannot judge a match; asking felt like the app's job pushed onto them |
| Cut-off 40 % | 60 % | Ali's laptop value; the per-cut-off tables (`score_tries.py`, `word_evidence.csv`) are kept so it can be changed from data |
| Local server | Cloud API | Privacy of video, no hosting cost, works offline |
