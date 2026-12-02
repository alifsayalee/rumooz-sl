"""Helper of tests/test_psl_sent_b_core.py (not a test itself): builds the synthetic stage-B world in the folder
given as argument, composes 40 B1 examples and prints ONE line, the SHA-256 of all of them. Run twice in two
separate processes, the two lines must be equal (determinism across processes, whatever the hash seed)."""
import hashlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

spec = importlib.util.spec_from_file_location("b_core_probe", ROOT / "tests" / "test_psl_sent_b_core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

comp = core._composer(Path(sys.argv[1]), "B1", seed=3)
h = hashlib.sha256()
for i in range(40):
    f, toks, kind = comp.example(i)
    h.update(np.ascontiguousarray(f).tobytes())
    h.update("|".join(toks).encode())
    h.update(kind.encode())
print(h.hexdigest())
