> **Historical note (M1, 25 Oct 2026):** this file was written for the old `prot2/ml` layout. The ML repo now lives at `D:\rumooz` with the `ml/` contents at the repo root; paths below are kept as written.

# Rumooz → Claude Code handover (read this first, 3 minutes)

Made in claude.ai on 25 Oct 2026, from the FYP Project chat about the data
problem (DGSE data fell through), the Zuo et al. paper, ISL transfer
learning, and the PSL dictionary / stories.

## What's inside

| Path | What it is | Who reads it |
|---|---|---|
| `FIRST_PROMPT.md` | The first message to paste into Claude Code | You → Claude Code |
| `CLAUDE.root-snippet.md` | 3 lines to add to `prot2/CLAUDE.md` | You |
| `docs/ml/PROJECT_CONTEXT.md` | Project summary, current situation, rules | Claude Code (auto-loaded via the snippet) |
| `docs/ml/HANDOFF_BRIEF.md` | The work plan: phases, tasks, "done when" | Claude Code + team |
| `docs/ml/research/` | Everything we found: data strategy, datasets, papers, continuous plan, mid-defense Q&A, sources | Team + Claude Code |
| `docs/ml/specs/data_format.md` | How landmarks, clips and the manifest are stored | Claude Code |
| `docs/ml/papers/` | The 4 PDFs we read (Zuo 2024, Rastgoo 2026, Hamza & Wali 2023 and 2025) | Anyone |
| `docs/ml/background/` | Copies of the project status + G1 defense primer | Claude Code |
| `ml/` | Starter Python package: layout, augmentation, repetition splitter, stitching, Zuo-style decoder, WER, splits, manifest. 37 unit tests, all passing | Claude Code |
| `ml/scripts/extract_landmarks.py` | MediaPipe extraction script (API checked, not yet run on real video) | Claude Code |

## How to install it (Windows, ~5 minutes)

1. Unzip and copy the **contents** of `rumooz_handover/` into `C:\Users\pc\Desktop\prot2\`.
   You should end up with `prot2\ml\`, `prot2\docs\ml\`, and the three
   top-level `.md` files next to `backend\` and `frontend\`.
2. Root `CLAUDE.md`:
   - If `prot2\CLAUDE.md` already exists, paste the contents of
     `CLAUDE.root-snippet.md` at the end of it.
   - If it doesn't exist, rename `CLAUDE.root-snippet.md` to `CLAUDE.md`.
3. Open a terminal in `prot2` and start Claude Code with your FYP folder
   added (quotes matter, the path has spaces):

   ```
   claude --add-dir "C:\Users\maliu\OneDrive - seecs.edu.pk\FYP"
   ```

   Run `/context` and check that `CLAUDE.md` (and the imported
   `PROJECT_CONTEXT.md`) show under memory files.
   - If OneDrive keeps files "online-only", right-click the FYP folder →
     "Always keep on this device" first.
   - The earlier notes put `prot2` under `C:\Users\pc\Desktop`. If Claude Code
     runs on a different Windows account or PC, the FYP path above won't exist
     there: copy the folder over or fix the path.
4. Paste everything inside `FIRST_PROMPT.md`.

## What stays in claude.ai

Research, reading papers, writing the proposal / defense material. Claude Code
does the hands-on work: downloading, extracting, training, testing.

## Things only humans can do (Claude Code can't)

- **Written OK from FESF / Deaf Reach** for using their dictionary and story
  videos (our IRB covers ethics, but FESF owns the videos).
- **Record the real test set**: about 10 people we never train on, with
  consent forms. Start now; it's the slowest step.
- **Confirm signer groups**: Claude Code will auto-group dictionary videos by
  signer; a person must check the groups.
- **Gloss 30–50 story sentences** (write the sign sequence for each line): needs
  a fluent PSL signer.
- **Decide with Waleed** which landmark model the phone app will run, so
  training data matches what the phone sees.
