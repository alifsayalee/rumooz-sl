r"""Local server of the learning module (FastAPI). Runs on the learner's own computer only (127.0.0.1).

    cd learning
    <python of sign-to-text\.venv-tasks> -m uvicorn server.app:app --port 8765

Endpoints
    GET  /api/status          what is installed: MediaPipe model, word model, reference videos
    GET  /api/course          units -> lessons -> words (with Urdu, video link, tested or not)
    GET  /api/video/{gloss}   HFAD reference video of one word
    POST /api/recognise       sign to text: a recorded sign -> the word (no target word)
    GET  /learn, /sign-to-text, /text-to-sign  the page (the dashboard is at /)
    GET  /api/landmark-model  the MediaPipe Holistic file, for the page's live framing coach
    /avatar, /clips_v4, /clips_v4_miko, /clips_hfad   Waleed's avatar and its sign clips, read straight from
                              text-to-sign (frontend/public/avatar and data/...), so his updates arrive with git pull
    POST /api/try             form: gloss + video (one try, webm/mp4) [+ session] -> verdict and message
Everything else is the built web page (learn-to-sign/frontend/dist), when it exists.
"""
from __future__ import annotations

import json

import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from scorer import attempt
from scorer.config import LEARNING, Settings, load_settings
from scorer.recogniser import Recogniser

from .course import Course

TEXT_TO_SIGN = LEARNING.parent / "text-to-sign"
# URL -> folder of Waleed's module. The clips are not in git: text-to-sign/README.md, "Get the data".
AVATAR_FILES = {"/avatar": TEXT_TO_SIGN / "frontend" / "public" / "avatar",
                "/clips_v4": TEXT_TO_SIGN / "data" / "clips_v4",
                "/clips_v4_miko": TEXT_TO_SIGN / "data" / "clips_v4_miko",
                "/clips_hfad": TEXT_TO_SIGN / "data" / "hfad" / "clips"}
MAX_UPLOAD_BYTES = 30 * 1024 * 1024


def avatar_ready() -> bool:
    """Waleed's avatar file and its clip index are on this computer (checked on every request: the clips can be
    unzipped while the server runs)."""
    return (AVATAR_FILES["/clips_v4"] / "clips_index.json").exists() and (AVATAR_FILES["/avatar"] / "jensen1.vrm").exists()     # a 10 s webcam clip is a few MB
# "learn" = normal use. In a test recording session (page opened with ?test=sign or ?test=non_sign) every try is
# labelled with what the person really did, so evaluation/score_tries.py can measure the scorer.
SESSIONS = {"learn", "sign", "non_sign"}


def create_app(settings: Settings | None = None, recogniser: Recogniser | None = None,
               course: Course | None = None, points=attempt.points_from_video) -> FastAPI:
    s = settings or load_settings()
    rec = recogniser or Recogniser.from_settings(s)
    crs = course or Course(cut=s.not_sure_pct)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        threading.Thread(target=rec.start, daemon=True).start()   # loading torch takes a while; serve meanwhile
        yield
        rec.close()

    app = FastAPI(title="Rumooz learning", lifespan=lifespan)

    @app.get("/api/status")
    def status() -> dict:
        return {"recogniser": rec.status(),
                "landmark_model": Path(s.task_model).exists(),
                "reference_videos": Path(s.hfad_videos).is_dir(),
                "not_sure_pct": s.not_sure_pct,
                "avatar": avatar_ready()}

    @app.get("/api/course")
    def get_course() -> dict:
        out = crs.as_dict(avatar=avatar_ready())
        for u in out["units"]:
            for lesson in u["lessons"]:
                for w in lesson["words"] + lesson["watch"]:
                    w["video_available"] = (not crs.is_avatar(w["gloss"])
                                            and (Path(s.hfad_videos) / crs.words[w["gloss"]]["video"]).exists())
        return out

    @app.get("/api/landmark-model")
    def landmark_model() -> FileResponse:
        """The MediaPipe Holistic file the server reads tries with; the page's live framing coach uses it too."""
        if not Path(s.task_model).exists():
            raise HTTPException(404, "MediaPipe model missing (setup.bat)")
        return FileResponse(s.task_model, media_type="application/octet-stream")

    @app.get("/api/video/{gloss}")
    def video(gloss: str) -> FileResponse:
        if gloss not in crs.words:                 # only names from words.csv: no paths from the request
            raise HTTPException(404, "no such word")
        path = Path(s.hfad_videos) / crs.words[gloss]["video"]
        if not path.exists():
            raise HTTPException(404, "reference video not downloaded (text-to-sign/backend/hfad/prepare_hfad.py)")
        return FileResponse(path, media_type="video/mp4")

    @app.post("/api/try")
    def try_sign(gloss: str = Form(...), video: UploadFile = File(...), session: str = Form("learn"),
                 person: str = Form("")) -> dict:
        if gloss not in crs.words or not crs.words[gloss]["model_label"]:
            raise HTTPException(404, "no such word")
        if session not in SESSIONS:
            raise HTTPException(422, f"session must be one of {sorted(SESSIONS)}")
        person = "".join(ch for ch in person if ch.isalnum() or ch in "-_")[:30]   # test sessions only: who signed
        data = video.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "recording too large")
        suffix = ".mp4" if (video.content_type or "").endswith("mp4") else ".webm"
        with tempfile.TemporaryDirectory() as tmp:  # the video is deleted as soon as its points are taken
            path = Path(tmp) / f"try{suffix}"
            path.write_bytes(data)
            w = crs.words[gloss]
            return attempt.run(path, w["word"], w["model_label"], s, rec, points=points, session=session,
                               person=person)

    urdu = {w["model_label"]: w["urdu"] for w in crs.words.values() if w["model_label"] and w["urdu"]}

    @app.get("/api/links")
    def links() -> dict:
        """Public links made by share_rumooz.bat (Cloudflare Quick Tunnel): the text-to-sign page's link, so the
        dashboard opened through the shared link can open the avatar too. Empty when nothing is shared."""
        try:
            return json.loads((LEARNING / "data" / "share_links.json").read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return {}

    @app.get("/api/recognise/words")
    def recognise_words() -> list[dict]:
        """Words to try on the sign-to-text page: Ali's demo list (sign-to-text/configs/demo/recommended.json),
        each with whether this app has its reference video, and its page in the PSL dictionary."""
        path = Path(s.same_sign).with_name("recommended.json")
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        out = []
        for r in rows:
            if not isinstance(r, dict) or not r.get("word"):
                continue
            w = str(r["word"])
            info = crs.words.get(w) or {}
            has = bool(info.get("video")) and (Path(s.hfad_videos) / info["video"]).exists()
            out.append({"word": w, "video": has, "url": str(r.get("url", ""))})
        return out

    @app.post("/api/recognise")
    def recognise(video: UploadFile = File(...)) -> dict:
        """Sign to text: which sign was this? (Ali's word model over all 6,420 signs, with the app's checks.)"""
        data = video.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "recording too large")
        suffix = ".mp4" if (video.content_type or "").endswith("mp4") else ".webm"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"try{suffix}"
            path.write_bytes(data)
            return attempt.recognise(path, s, rec, urdu=urdu, points=points)

    for url, folder in AVATAR_FILES.items():
        if folder.is_dir():
            app.mount(url, StaticFiles(directory=folder), name=url.strip("/"))
    dist = LEARNING / "frontend" / "dist"
    for page in ("/learn", "/sign-to-text", "/text-to-sign"):              # pages of the one-page app (Rumooz dashboard)
        app.add_api_route(page, lambda: FileResponse(dist / "index.html"), methods=["GET"], include_in_schema=False)
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="web")
    return app


app = create_app()
