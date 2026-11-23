"""Build one fake grid, run indep.py (ddof 0 and 1) and the scorer, compare. One process at a time (RAM).
    python -I drive.py <kind> <name> [<params json>]"""
import json, subprocess, sys
from pathlib import Path
PY = [sys.executable, "-I"]
kind, name = sys.argv[1], sys.argv[2]
params = sys.argv[3] if len(sys.argv) > 3 else None
g = Path("grids") / name
o = Path("out")
if kind == "existing":
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import fakelib as F
    F.make_ref(g, g.parent / (g.name + "_ref"))
    kind = "syn"
else:
    subprocess.run(PY + ["build_fake.py", kind, str(g)] + ([params] if params else []), check=True, stdout=subprocess.DEVNULL)
ref = "default" if kind.startswith("real") else str(Path("grids") / (name + "_ref"))
r1 = subprocess.run(PY + ["indep.py", str(g), str(o / f"indep_{name}.json"), "--ddof", "0"], capture_output=True, text=True)
print(r1.stdout.strip(), r1.stderr.strip()[-500:])
subprocess.run(PY + ["indep.py", str(g), str(o / f"indep_{name}_ddof1.json"), "--ddof", "1"], capture_output=True, text=True)
r2 = subprocess.run(PY + ["run_scorer.py", str(g), str(o / f"scorer_{name}"), ref, "default"], capture_output=True, text=True)
print(r2.stdout.strip(), r2.stderr.strip()[-800:])
if r1.returncode == 0 and r2.returncode == 0:
    r3 = subprocess.run(PY + ["compare.py", str(o / f"indep_{name}.json"), str(o / f"scorer_{name}"), "--show", "3"],
                        capture_output=True, text=True)
    print(r3.stdout.strip(), r3.stderr.strip()[-500:])
    r4 = subprocess.run(PY + ["compare.py", str(o / f"indep_{name}_ddof1.json"), str(o / f"scorer_{name}"), "--show", "1"],
                        capture_output=True, text=True)
    print("ddof1:", r4.stdout.strip().splitlines()[0] if r4.stdout else r4.stderr[-300:])
