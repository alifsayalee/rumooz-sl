# Rumooz — PSL text-to-sign avatar

Part of **Rumooz – Two-way Pakistan Sign Language Communication and Learning Platform**
(FYP, BSCS, SEECS NUST). This folder (`text-to-sign/` in the `rumooz-sl` repository) holds the **text → sign avatar**
feature: it turns Pakistan Sign Language (PSL) dictionary videos into 3D avatar animation.
The sign → text recogniser lives next door in `../sign-to-text/`.

> **Moved on 30 Nov 2026** from `github.com/Waleed987/Rumooz` (history kept, file contents
> unchanged). The old repository is no longer used. Run every command below from inside
> `text-to-sign/`.

```
PSL dictionary videos ─► backend pipeline (MediaPipe + retargeting) ─► data/clips/*.json ─► frontend player (three.js + VRM avatar)
```

### How it works

![Text-to-sign diagram: the backend builds one avatar clip per dictionary sign; the browser turns typed text into a list of signs and plays them on the avatar](readme/text-to-sign-diagram.png)

① **Build the sign library (offline, Python).** Dictionary videos go through MediaPipe, then are
cleaned, turned into avatar bone rotations and checked so the hands don't pass through each
other. The result is one JSON clip per sign. ② **Play signs (browser).** Typed text is matched to
the longest dictionary phrase; words without a sign are fingerspelled. The clips are cross-faded
and played on the VRM avatar. Grey dashed boxes are planned, not built yet.

Diagram source: [`readme/text-to-sign-diagram.mmd`](readme/text-to-sign-diagram.mmd) (Mermaid).
After editing it, re-render the image with
`npx -p @mermaid-js/mermaid-cli mmdc -i readme/text-to-sign-diagram.mmd -o readme/text-to-sign-diagram.png -s 2 -b white`.

**Status (Oct 2026):** the English alphabet works (26 letters, one-handed and two-handed variants).
You can type a word in the browser and the avatar fingerspells it. Whole words are next.

---

## 1. What you need installed

| Tool | Version | Check with |
|---|---|---|
| Git | any recent | `git --version` |
| Python | 3.10 – 3.12 recommended (3.13 also worked in testing) | `python --version` |
| Node.js | 22 LTS recommended (minimum 20.19) | `node --version` |

Windows: install Python from python.org and tick **"Add python.exe to PATH"**.
Mac/Linux: use `python3` instead of `python` in the commands below.

## 2. Get the code

```bash
git clone https://github.com/alifsayalee/rumooz-sl.git
cd rumooz-sl/text-to-sign
```

The repository is private: ask Ali to add you as a collaborator first.

## 3. One-time setup

**Windows (Command Prompt):**

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r backend\requirements.txt
python backend\pipeline\download_models.py

cd frontend
npm install
cd ..
```

**Mac / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
python backend/pipeline/download_models.py

cd frontend && npm install && cd ..
```

`download_models.py` puts the MediaPipe model files in `backend/pipeline/models/`.
Activate the virtual environment (`.venv\Scripts\activate`) every time you open a new terminal.

## 4. Get the data (not in git)

The `data/` folder is **not** in the repository: the videos are large (the alphabet alone is
~400 MB, the full dictionary is tens of GB) and they belong to FESF (psl.org.pk), who gave our
team permission to use them. Choose one:

The repository does contain the **empty folder structure** of `data/` (each folder holds only a
`.gitkeep` placeholder), so after cloning you just fill the folders in.

**Option A — download the shared zips (fastest).** Get them from the team Google Drive folder:
**[Rumooz data on Google Drive](https://drive.google.com/drive/folders/1p_kJLz_YMN8ebPmQxWFqvTs3qpv54FUs?usp=drive_link)**
(ask Ali for access if it doesn't open). Unzip each one into its matching empty folder:

| Zip | Unzip into | Needed for |
|---|---|---|
| `clips.zip` | `data/clips/` | original clips (`/clips`) |
| `clips_v3.zip` | `data/clips_v3/` | "Improved (v3)" option |
| `clips_v4.zip` | `data/clips_v4/` | "Complete signs (v4)" option, HFAD trial |
| `clips_v4_miko.zip` | `data/clips_v4_miko/` | the Miko avatar |
| `hfad_clips.zip` | `data/hfad/clips/` | "Fill gaps with HFAD signs" |
| `psl_videos.zip` *(optional, large)* | `data/raw/psl_dictionary/videos/` | avatar-vs-video comparison, rebuilding clips |

After unzipping, the JSON files must sit directly in the folder (e.g.
`data/clips_v4/clips_index.json`), not in an extra nested folder like `data/clips_v4/clips_v4/`.
With the clips folders filled you can skip straight to step 6.

Sharing the data: zip each folder above separately (thousands of small files upload to Drive
slowly and often fail). Don't share `landmarks*`, `clips_backup`, `debug` or the other `hfad/`
subfolders: they are caches the app never reads. Never share `frontend/.env.local` (it holds
your Groq API key).

**Option B — download and build it yourself.**

```bat
python backend\scraper\psl_scraper.py --categories 101-english-alphabet
```

* About 51 videos for the alphabet. The scraper is polite (one request every 1.5 s) and
  **resumable**: stop it with Ctrl+C and run the same command later to continue.
* Please don't run the full dictionary download on several laptops — download once and share
  the folder (Option A).

## 5. Build the avatar clips

```bat
python backend\pipeline\build_clips.py --category english-alphabet
```

* Runs MediaPipe on every video (slow, roughly 10–20 s per video), cleans the motion and
  writes one clip per video to `data/clips/` plus `data/clips/clips_index.json`.
* The MediaPipe step is cached in `data/landmarks/`. After changing `clean.py` or
  `retarget.py`, rebuild just the clips in seconds:
  `python backend\pipeline\build_clips.py --category english-alphabet --no-extract --force`
* If you copied clips from a teammate and want to regenerate them, add `--force`.

## 6. Run the avatar in the browser

```bat
cd frontend
npm run dev
```

Open <http://localhost:5173>.

* **Sign player** — type a word (e.g. `ali`) and press *Sign*, or click a letter.
  Choose one-handed (v1) or two-handed (v2) alphabet and the speed.
* **Document reader** — upload a PDF, Word (.docx) or .txt file (or paste text). The document
  shows on the left and the avatar signs it on the right, one sentence at a time, highlighting the
  word being signed. Click a sentence to sign from there; space = play/pause, arrows = previous/next.
  Text is read in the browser (nothing is uploaded). Old .doc files
  are not supported. After pulling this, run `npm install` once (adds `pdfjs-dist`).
  **Photos and scanned PDFs** (JPG/PNG, or a PDF with no text layer) are read with OCR (Tesseract.js,
  free, runs in the browser; `npm install` adds `tesseract.js`). The first OCR downloads the engine and
  ~10 MB of English data from the jsdelivr CDN (cached after). OCR text opens in a box to correct before
  signing. Options → OCR language: English or English + Urdu. Scanned PDFs: first 30 pages.
* **HFAD signs in both pages** — the Sign player and Document reader sign words psl.org.pk has no
  sign for with HFAD signs (blue chips) instead of fingerspelling them; psl.org.pk always wins when it
  has the word. Option "Fill gaps with HFAD signs". Needs `data/hfad/clips`
  (`python backend/hfad/build_clips_hfad.py`); without it only psl.org.pk is used. Logic: `src/signSources.ts`.
* **Avatar rig test** — checks that the avatar has all the bones the clips need.
* Look at one frame of one clip:
  `http://localhost:5173/?clip=101-english-alphabet/134-a_v1.json&frame=40`
* On your phone (same Wi-Fi): `http://<laptop-IP>:5173` (find the IP with `ipconfig`).

If the page says *"clips_index.json not found"*, you skipped step 4/5 — there are no clips yet.

---

## Project structure

```
text-to-sign/
├── readme/                    diagram shown in this README (.png + Mermaid source)
├── shared/                    contract between backend and frontend
│   ├── clip_format.md         what a clip file contains (read this first)
│   ├── clip.schema.json       same, machine-checkable
│   └── rest_pose.json         avatar skeleton rest pose used by the retargeting
├── backend/                   Python
│   ├── config.py              all paths and settings
│   ├── requirements.txt       install this one (covers the scraper too)
│   ├── scraper/psl_scraper.py downloads the psl.org.pk dictionary (videos + metadata)
│   ├── pipeline/
│   │   ├── download_models.py     MediaPipe model files
│   │   ├── extract_landmarks.py   video → body / hand / face landmarks (.npz)
│   │   ├── clean.py               trim, fill gaps, smooth, pick one of the two repetitions, 30 fps
│   │   ├── retarget.py            landmarks → VRM bone rotations
│   │   └── build_clips.py         runs everything, writes data/clips/
│   └── tools/extract_rest_pose.py   re-run when the avatar changes
├── frontend/                  Vite + React + TypeScript
│   ├── public/avatar/jensen1.vrm   the avatar (made in VRoid Studio)
│   └── src/
│       ├── player/            ★ plain TypeScript + three.js, no React → reused in the mobile app
│       ├── document/          text from PDF/DOCX/TXT, sentence splitting, word ↔ sign mapping
│       └── pages/             LetterPlayer (sign player), DocumentReader, AvatarTest (rig check)
└── data/                      only the empty folders are in git (see step 4)
    ├── raw/psl_dictionary/    videos + manifest.csv from the scraper
    ├── landmarks/             MediaPipe output (cache, not shared)
    ├── clips/                 final animation clips used by the frontend
    ├── clips_v3/, clips_v4/, clips_v4_miko/   newer pipeline versions
    └── hfad/clips/            HFAD signs
```

**Rule of thumb:** the backend makes clips, the frontend only plays them. If you change the clip
format, update `shared/clip_format.md`, `backend/pipeline/retarget.py` and
`frontend/src/player/types.ts` together.

## Working together

* Pull before you start: `git pull`. Work on a branch for bigger changes:
  `git checkout -b feature/<name>`.
* Never commit the contents of `data/`, `.venv/`, `node_modules/` or model files (`text-to-sign/.gitignore` already blocks them; only the `data/**/.gitkeep` placeholders are tracked).
* Only change files inside `text-to-sign/`; `sign-to-text/` is Ali's part.
* Agree who rebuilds the shared clips, so two people don't produce different versions.

## Changing the avatar

Put the new `.vrm` in `frontend/public/avatar/`, update `AVATAR_URL` in
`frontend/src/pages/useAvatarStage.ts`, then:

```bat
python backend\tools\extract_rest_pose.py frontend\public\avatar\NEW.vrm
python backend\pipeline\build_clips.py --no-extract --force
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found (Windows) | Reinstall Python with "Add to PATH", or use `py` instead of `python` |
| `pip install mediapipe` fails | Your Python version is too new/old — use Python 3.10–3.12 |
| `Missing model file(s)` | Run `python backend/pipeline/download_models.py` |
| `npm run dev` errors about Node version | Install Node 22 LTS |
| Page loads but no letters listed | No clips yet — do step 4 and 5 |
| Avatar does not appear | Check `frontend/public/avatar/jensen1.vrm` exists (it is in git) |

## Known limitations (v1)

* Finger shapes come from a single camera: closed fists and overlapping hands are the least accurate.
* Shoulders (clavicles), legs and eye gaze are not animated.
* Facial expressions need `face_landmarker.task`; the avatar only has basic VRM expressions
  (no eyebrow raise/furrow yet).
* Fingerspelling joins isolated dictionary clips with blending; transitions are not captured from real signing.
* Two alphabets exist in the dictionary (one-handed v1, two-handed v2); which one is standard PSL
  fingerspelling is still to be confirmed with FESF.

## Data and licences

* PSL dictionary videos © Family Educational Services Foundation (FESF), psl.org.pk — used with
  their permission for this FYP. Do not redistribute the videos publicly.
* HFAD clips (`backend/hfad/`) are CC BY 4.0: credit the Hamza Foundation Academy for the Deaf wherever they are shown.
* The avatar's licence is set to personal / non-profit use. Keep this repository private.
