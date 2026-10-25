# Rumooz: project context for Claude Code

## The project
"Rumooz – Two-way Pakistan Sign Language Communication Platform". BSCS final
year project (FYDP), SEECS, NUST, 2023 intake.

- Team: Muhammad Ali Usman (recognition engine, M1), Muhammad Waleed Younas
  (avatar M4, app/backend M5), Wania Mateen (data & corpus M2, learning module).
- Advisor: Dr. Aimal Tariq Rextin. Dr. Fahad Ahmed Satti guides informally and
  is PI on the IRB.
- Product: Android-first Flutter app + FastAPI backend. One PSL recognition
  engine on the phone (MediaPipe landmarks → small GCN / transformer) powers
  sign→text/speech ("Live Translate") and a Duolingo-style learning module that
  scores the learner's own signing. Later: speech/text→avatar, video-call
  captions, video/voice uploads.
- Staging: FYDP-I = signer-independent isolated recogniser + Live Translate +
  learning v1. FYDP-II = continuous (sentence) recognition, avatar, calls,
  uploads.

## Proposal targets (Table 11 of the proposal)
- Isolated sign top-1 accuracy on NEW signers: ≥75% minimum / 85% target (100 signs).
- Continuous WER: ≤40% minimum / 30% target.
- Latency: ≤1.5 s minimum / 0.8 s target.
- SUS usability: ≥70 / 80.
These assumed rich DGSE data. They may need to be relabelled as stretch goals;
that is the team's decision, not Claude Code's.

## Current situation (Oct 2026)
- The ministry's data (DGSE) fell through. We now rely on public PSL data,
  mainly the psl.org.pk dictionary (each sign performed twice, few signers),
  plus small research datasets, plus ISL/ASL data for pretraining.
- IRB approved (department, government, ministry) with permission to use any
  available PSL data. FESF / Deaf Reach own the psl.org.pk videos; the team will
  get a written OK from them.
- The team got grilled on data at the G1 proposal defense; the mid defense must
  answer "where is your data and how do you know it works?".
- The advisor asked us to study (a) Zuo, Wei & Mak 2024 (online continuous
  recognition by sliding an isolated-sign model) and (b) transfer learning from
  an Indian Sign Language model (PSL and ISL are closely related).
- The team has little time for data collection.

## The plan in one paragraph
Train on the PSL dictionary (split into two repetitions, landmarks only),
stretch it with landmark augmentation and (later) avatar-rendered signers,
start from an ISL-pretrained pose model (OpenHands) and/or an ASL landmark
model, and test ONLY on ~10 real people we never train on. For sentences: train
on stitched single signs (Rastgoo 2026 recipe) and decode with a sliding window
+ voting (Zuo 2024); test on real PSL story sentences from psl.org.pk that a
fluent signer has glossed. Details: `docs/ml/research/`.

## Non-negotiable rules
1. Every reported accuracy says whether it is signer-independent. Headline
   numbers are signer-independent only.
2. Never train on the test set (`is_test_only == "1"` in the manifest).
3. Synthetic data (stitched sentences, avatar signers) is for TRAINING only.
4. Store landmarks, not raw videos, in anything shared; raw videos never go in git.
5. Training and the phone must use the same landmark model + version.
6. Don't claim "first" or "state of the art" anywhere; say "to our knowledge".

## Repo layout
ML repo (this one): `D:\rumooz`, GitHub `alifsayalee/rumooz-sl` (private). The handover `ml/` contents
are at the repo root (`rumooz_ml/`, `scripts/`, `tests/`, `configs/`), docs in `docs/ml/`,
data in `data/`, checkpoints in `models/`, OpenHands clone in `third_party/OpenHands`.

App repo (`prot2`, separate):
- `backend/` FastAPI (app factory `app/main.py`, routes in `app/api/routes/`,
  `GET /api/v1/health`; mediapipe listed in `requirements-ml.txt`).
- `frontend/` Flutter, Android-first, package `rumooz`, org `pk.edu.nust.seecs`.
- Setup scripts: `setup.bat`, `run-backend.bat`, `run-frontend.bat` (Windows PC).

## The FYP folder (source of truth for scope)
The team's full FYP folder is at `C:\Users\maliu\OneDrive - seecs.edu.pk\FYP` (OneDrive). It holds the final
proposal (`Rumooz_FYP_Proposal_Final.docx`; earlier versions under `Proposal/`),
the team notes, the Section 5 diagrams and the lit folder (SMPL-X, SGNify,
Flash & Hogan). Claude Code is started with `--add-dir` on this folder. Read
the FINAL proposal for scope, objectives and targets. Treat the folder as
read-only: never edit, move or delete anything there; write outputs into `D:\rumooz`.

## Background files
`docs/ml/background/` has the project status notes and the G1 defense primer
(proposal scope, gaps, objectives, modules, numbers). They are older (Sep/Oct
2026) and still assume DGSE data; where they conflict with this file, this file wins.
