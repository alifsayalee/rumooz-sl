"""The one place the word model plugs in: clip points in, word scores out.

The model runs in sign-to-text's training environment (torch), so it is not imported here. Ali's answer
server scripts/demo/word_predictor.py is started as a second process and spoken to over stdin / stdout:
we write the path of a points file, it writes back one JSON line:

    {"ok": true, "top": [["mother", 81.2], ["sister", 6.0], ...], "top_raw": [...], "frames_25": 52}

"top" holds shares in % over ALL 6,420 signs the model knows (never only the lesson words), with
same-sign labels (configs/demo/same_sign.json) already added together.

When the model file is not on this laptop the recogniser reports "missing_model" and every other part of
the learning module still works (reference videos, recording, the framing and movement checks).
"""
from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

from .config import SIGN_TO_TEXT, Settings

PREDICTOR = SIGN_TO_TEXT / "scripts" / "demo" / "word_predictor.py"


class Recogniser:
    def __init__(self, command: list[str] | None, missing: str | None = None):
        """command: how to start the answer server; missing: why it cannot start (then command is None)."""
        self.command = command
        self.state = missing or "stopped"
        self.error = ""
        self.info: dict = {}
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, s: Settings, top: int = 5) -> "Recogniser":
        if not Path(s.word_model).exists():
            return cls(None, "missing_model")
        if not Path(s.train_python).exists():
            return cls(None, "missing_python")
        cmd = [str(s.train_python), "-I", str(PREDICTOR), "--model", str(s.word_model), "--top", str(top)]
        if Path(s.same_sign).exists():
            cmd += ["--groups", str(s.same_sign)]
        return cls(cmd)

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def status(self) -> dict:
        return {"state": self.state, "error": self.error, "words": self.info.get("words")}

    def start(self) -> None:
        if self.command is None or self.ready:
            return
        self.state = "starting"
        try:
            self._proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          text=True, encoding="utf-8")
            self.info = self._read()
            if not self.info.get("ready"):
                raise RuntimeError(f"the answer server did not start: {self.info}")
            self.state = "ready"
        except Exception as e:  # noqa: BLE001  (shown on the status line; the rest of the app keeps working)
            self.state, self.error = "failed", f"{type(e).__name__}: {e}"
            self.close()

    def _read(self) -> dict:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("the answer server ended")
            line = line.strip()
            if line.startswith("{"):        # anything else (warnings from torch) is skipped
                return json.loads(line)

    def score(self, npz: Path) -> dict:
        """Word scores for one points file. Raises RuntimeError when the model is not running."""
        if not self.ready:
            raise RuntimeError(f"the recogniser is not running ({self.state})")
        with self._lock:                    # one clip at a time: the protocol is one line in, one line out
            assert self._proc is not None and self._proc.stdin is not None
            try:
                self._proc.stdin.write(str(npz) + "\n")
                self._proc.stdin.flush()
                return self._read()
            except Exception as e:  # noqa: BLE001
                self.state, self.error = "failed", f"{type(e).__name__}: {e}"
                raise RuntimeError(self.error) from e

    def close(self) -> None:
        p, self._proc = self._proc, None
        if p is None:
            return
        try:
            if p.poll() is None and p.stdin:
                p.stdin.write("quit\n")
                p.stdin.flush()
                p.wait(timeout=10)
        except Exception:  # noqa: BLE001
            p.kill()
        for pipe in (p.stdin, p.stdout):
            try:
                if pipe:
                    pipe.close()
            except OSError:
                pass
        if self.state == "ready":
            self.state = "stopped"
