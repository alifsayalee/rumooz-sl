# HFAD trial page (removable)

A separate "HFAD trial" tab to check the HFAD signs on the avatar. It only **reads** the main v4
clips (for comparison and for mixed sentences); it changes nothing in the main pages or data.

* **Check one sign**: HFAD source video (left) and avatar (right) from the same start point;
  "Play psl.org.pk ..." plays the main clip of the same word for comparison. ⚠ = weak hand tracking.
* **Sentence (main + HFAD)**: psl.org.pk v4 signs first, HFAD fills the gaps (or HFAD first).
  Orange chips = HFAD.

Open: `npm run dev` -> http://localhost:5173/?page=hfad (or the "HFAD trial" tab).
Data: `python backend/hfad/build_clips_hfad.py` builds `data/hfad/clips`.

## Remove it

1. Delete `frontend/src/hfad_trial/` and `frontend/vite.hfad.ts`.
2. Delete the lines marked `HFAD-TRIAL` in `frontend/src/App.tsx` (3 lines) and
   `frontend/vite.config.ts` (2 lines).

The HFAD data (`data/hfad`) and scripts (`backend/hfad`) are separate; delete them too if you drop HFAD.
