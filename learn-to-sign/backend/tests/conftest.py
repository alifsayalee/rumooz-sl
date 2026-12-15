"""Tests run from any folder: put learn-to-sign/backend/ on the import path."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
