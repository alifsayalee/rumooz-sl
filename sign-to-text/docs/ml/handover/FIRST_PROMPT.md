> **Historical note (M1, 25 Oct 2026):** this file was written for the old `prot2/ml` layout. The ML repo now lives at `D:\rumooz` with the `ml/` contents at the repo root; paths below are kept as written.

# Paste everything below the line into Claude Code (started in the prot2 folder)

---

You're picking up the data and recognition work for Rumooz, our final-year project (Pakistan Sign Language recognition + learning app). A handover from claude.ai is now in this repo.

0. My full FYP folder is at `C:\Users\maliu\OneDrive - seecs.edu.pk\FYP` (added with --add-dir). It is READ-ONLY for you: never edit, move or delete anything in it. Find the final proposal (`Rumooz_FYP_Proposal_Final.docx`, or the newest proposal file if the name differs), read it, and give me a 10-line summary of scope, objectives and targets. If it conflicts with `docs/ml/PROJECT_CONTEXT.md` (which assumes the DGSE data is gone), list the conflicts; don't resolve them yourself.
1. Read, in this order: `docs/ml/PROJECT_CONTEXT.md` (already in your memory), `docs/ml/HANDOFF_BRIEF.md`, `ml/CLAUDE.md`, `docs/ml/specs/data_format.md`. Skim `docs/ml/research/` (especially `01_data_strategy.md` and `04_continuous_plan.md`) so you know why things are the way they are.
2. Phase 0 from the brief: create a separate virtual environment for `ml/` (don't touch the backend venv), install `ml/requirements-core.txt`, and run `python -m pytest ml/tests -q`. All 37 tests should pass. Then look at `frontend/` and `backend/` and tell me which MediaPipe landmark model and version the app could realistically run on Android, so we can pin the same one for training. Don't change backend or frontend code.
3. Phase 1 pilot: work out how the current psl.org.pk dictionary pages expose their video links (the site was rebuilt; the old `hmhamza/psl-dataset` Selenium toolkit may not work). Build a polite crawler (about 1 request per second, resumable, cached) and produce the crawl index for **20 words only**. Show me the index and the plan for the full crawl before downloading everything.

Ground rules (also in ml/CLAUDE.md): small commits; ask before downloading more than ~1 GB, deleting anything, or touching backend/frontend; never put raw videos in git; never train on the test set; every reported number must say whether it is signer-independent.

When you finish step 3, stop and give me a short status: what works, what's blocked, what you need from a human.
