# Rumooz FYP — status and decisions (as of 30 Sep 2026)

## Project
- Title on TMS: "Rumooz – Two way Pakistan Sign Language Communication Platform" (created 05/08/2026).
- Team: Muhammad Ali Usman, Muhammad Waleed Younas, Wania Mateen. BSCS, 2023 intake, SEECS NUST.
- Advisor: Dr. Aimal Tariq Rextin (since 02/09/2026). Dr. Fahad Ahmed Satti guides informally (not on TMS). Co-advisor: none.
- Knowledge groups: SE, DL, HCI.
- G1 Proposal Defense: Friday 2 Oct 2026, ≤15 min incl. Q&A, KG committee; proposal uploaded on PMS beforehand. G1 = 20% (10% advisory + 10% evaluation).

## Scope committed in the proposal
- 9 features: sign→text/speech (camera, MAJOR), speech/text→avatar, video-call captions, gamified Duolingo-style PSL learning with camera feedback (probability score), video upload, voice-clip upload, continuous (not isolated) PSL.
- Staged: FYDP-I = signer-independent isolated recogniser + Live Translate + learning v1 (MVS); FYDP-II = continuous sentence recognition on a self-collected corpus, avatar, video calls, uploads.
- Platform: mobile-first Android (Flutter proposed), on-device MediaPipe landmarks + pose GCN/transformer; FastAPI backend.
- Data: PakSign (NUST, 52 signs) as baseline; team pilot corpus (100 signs); DGSE corpus — LOI signed with DGSE (ministry), who offered diverse signers (children/adults, men/women, varied skin tones) and glossing help; data expected ~6 months out per Dr. Fahad (15/09).
- Baselines/targets: reproduce Efficient-Sign (random + leave-one-signer-out); WER ≤40% min / 30% target on continuous; ≥75%/85% top-1 signer-independent on 100 signs; SUS ≥70/80; deaf-rated avatar ≥80/86%.

## Deliverables produced
- `FYP/Proposal/Rumooz_FYP_Proposal.docx` + `.pdf` (29 pages incl. front matter) and `Rumooz_Proposal_Notes_for_Team.md` (assumptions, unverified references, trimming order) in the OneDrive FYP folder.
- Advisor guidance relayed 29/09: 10–12 pages, own words (AI check); team chose 20–25 and will trim.
- 30/09: Work split — Waleed edits Sections 1–4; Ali edits Section 5 onward. Waleed's brief: trim technical detail in the modules, remove exaggerated/false claims, replace the over-detailed architecture diagrams with high-level + module-wise Mermaid diagrams.
- 30/09: Section 5 cut from ~3,300 to ~2,500 words incl. tables (5.1 is Ali's own edit). Six Mermaid diagrams (Fig 1 architecture, Fig 2–6 one per module M1–M5); PNG + .mmd sources in `Rumooz_Section5_Diagrams.zip`.
- 30/09: **`Rumooz_FYP_Proposal_v2.docx`** = the original proposal with the new Section 5 spliced in (Sections 1–4 and 6–8 untouched). TOC, List of Figures (now 7 entries) and List of Tables page numbers re-typed from a LibreOffice render; Gantt renumbered to Figure 7 in caption, list and Section 6 text. Old Section 5 images removed. Still 29 pages. Page numbers may shift by one in Word — re-check after Waleed's Sections 1–4 edits land.
- Claims removed/softened in Section 5: "SGNify verified on PSL in internship work" (no such work in the doc — removed); DGSE recording dates Dec 2026–Mar 2027 (now "FYDP-II once DGSE scheduling is confirmed"); "first public PSL sentence resource" (now "to the team's knowledge"); handshape/location/movement decomposition in the learning scorer (dropped — only the probability score is committed); Table 12 cut from 15 to 9 metrics; Table 13 cut from 9 to 6 risks; Table 11 secondary-baseline row merged.

## Prototype codebase (20 Oct 2026)
- Location (app repo, as of Sep 2026): `C:\Users\pc\Desktop\prot2` on Ali's PC. ML work moved to `D:\rumooz` in Oct 2026. `backend/` (FastAPI, no DB yet, mediapipe in requirements-ml.txt) + `frontend/` (Flutter, Android-first, package name `rumooz`, org `pk.edu.nust.seecs`).
- Backend: `app/main.py` app factory + CORS; routers registered in `app/api/router.py`; one file per feature in `app/api/routes/`; `GET /api/v1/health` reports API + mediapipe versions. Tests pass (pytest).
- Frontend: `lib/core/config.dart` (API_BASE_URL dart-define, default http://10.0.2.2:8000), `lib/services/api_client.dart` (all HTTP), `lib/features/<feature>/`; home screen shows backend status and lets you edit the URL for a physical phone.
- Setup: `setup.bat` (Python venv + pip, installs Flutter via git into C:\src\flutter if missing, `flutter create` for android/, pub get, analyze, test, doctor). `run-backend.bat`, `run-frontend.bat`. Flutter side was written without a Flutter SDK available, so its first real check is setup.bat on Ali's PC.
- Next: one-sign prototype ("hello" PSL video → MediaPipe landmarks on server, cached → avatar playback in app).

## Open items
- Merge Waleed's Sections 1–4 edits into v2, then re-check TOC/list page numbers (typed text, not fields).
- Rewrite in own words before the AI-similarity check; trim per notes file.
- Confirm work division and costing (both were proposed, not agreed in chat).
- Requirements engineering visit to NSEC-HIC not yet documented.
- Section 4.4 (Table 9) and objective 2 in 4.1 still say "first PSL sentence-level corpus" and list the SMPL-X avatar — Waleed's sections; should match the softened wording in 5.4/5.6.
- Check whether PakSign's data is actually available to the team (listed as a training source in 5.2/5.4).
