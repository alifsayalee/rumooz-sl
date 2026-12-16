"""Stands in for sign-to-text/scripts/demo/word_predictor.py in tests: same stdin / stdout protocol.

The answer for a points file is read from a JSON file next to it (<name>.answer.json), so a test decides what
the "model" says without torch or a model file."""
import json
import sys
from pathlib import Path

print("some warning line that is not JSON", flush=True)
print(json.dumps({"ready": True, "words": 6420, "closed": 0, "groups": 1}), flush=True)
for line in sys.stdin:
    path = line.strip()
    if path == "quit":
        break
    answer = Path(path).with_suffix(".answer.json")
    if not answer.exists() and path.endswith(".sign.npz"):          # the cut sign of a try (scorer/cut.py)
        answer = Path(path[: -len(".sign.npz")] + ".answer.json")
    if answer.exists():
        print(answer.read_text(encoding="utf-8").strip(), flush=True)
    else:
        print(json.dumps({"ok": False, "error": "no answer prepared"}), flush=True)
