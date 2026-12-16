# Rumooz

Final-year project, NUST SEECS: a classroom app for Pakistan Sign Language (PSL).
This repository is private.

| Folder | What it is | Who |
|---|---|---|
| [`sign-to-text/`](sign-to-text/) | The recogniser: a signer signs, the app says which word it was. Code, plans, configs and results. Start with [`sign-to-text/README.md`](sign-to-text/README.md). | Ali |
| [`text-to-sign/`](text-to-sign/) | The avatar: text goes in, signing comes out. Code, pipeline, frontend player and results. Start with [`text-to-sign/README.md`](text-to-sign/README.md). | Waleed |
| [`learn-to-sign/`](learn-to-sign/) | The learning module: PSL lessons in levels, a teacher video or the avatar, and the learner's own try checked by the recogniser. Also serves the dashboard and the sign-to-text page. Start with [`learn-to-sign/README.md`](learn-to-sign/README.md). | Wania |

Each part keeps its own code, environments and notes inside its own folder.

## Run the whole app (Windows)

1. Put the team data in place: unzip the avatar clip zips into `text-to-sign/data/` (see
   [`text-to-sign/README.md`](text-to-sign/README.md), "Data"). For speech and photo input,
   Waleed's Groq key goes in `text-to-sign/frontend/.env.local` (never commit it).
2. Double-click **`setup_rumooz.bat`** once. It sets up the word model, the web page and the
   avatar page, and runs the tests.
3. Double-click **`start_rumooz.bat`**. The dashboard opens at http://127.0.0.1:8765 with three cards:

| Card | Opens | Module |
|---|---|---|
| Sign to text | http://127.0.0.1:8765/sign-to-text: sign one word to the webcam, read the word (Ali's word model, 6,420 signs) | sign-to-text |
| Text to sign | http://localhost:5173: type or say a sentence, the avatar signs it | text-to-sign |
| Learn to sign | http://127.0.0.1:8765/learn: levels, teacher, your own try checked | learn-to-sign |

To show it to someone on another computer, keep `start_rumooz.bat` running and double-click
**`share_rumooz.bat`**. It makes a public `https://….trycloudflare.com` link (Cloudflare Quick Tunnel: free,
no account) and copies it. Anyone with the link can use the app while that window stays open and the
laptop is awake; close the window to stop sharing. Each run makes a new link.

The sign-to-text page uses the same model file (`learn-to-sign/models/model.pt`, Ali's
`H5_MIX_front_ALL_27658`) and the same MediaPipe points as `sign-to-text/scripts/demo/webcam_word_test.py`,
served by the learn-to-sign server (`POST /api/recognise`). Nothing inside `sign-to-text/` or
`text-to-sign/` was changed to build the dashboard.

**Moved on 30 Nov 2026.** Everything that was at the top of this repository before that day is now
inside `sign-to-text/`, with the same folder layout and unchanged file contents. Run every
`sign-to-text` command from inside that folder.

The team's data files are attached to the private release
[`data-v1`](https://github.com/alifsayalee/rumooz-sl/releases/tag/data-v1) (release files, not
part of the git history).
