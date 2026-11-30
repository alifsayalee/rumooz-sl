"""Write the M6a ("Track A", ASL) Kaggle kernel folders under kaggle_upload/ (git-ignored):

    kernel_m6a_m3proto/   rumooz-m6a-m3proto   asl_stgcn + stgcn_scratch, M3 protocol (m6a_m3proto.yaml), shots 1 / 2,
                                               seeds 0-2, 200 epochs, weights saved -> Hassan scored locally
    kernel_m6a_asl_B/     rumooz-m6a-asl-b     asl_stgcn_B (M5 rung B): pilot 200/400/600 x seeds 0-1 on the held-out
                                               dictionary take -> grid shots 1 / 2 x seeds 0-2 (weights saved)
    kernel_m6a_asl_C/     rumooz-m6a-asl-c     asl_stgcn_C (M5 rung C), same

    .venv\\Scripts\\python scripts\\asl_m6a_kernels.py [--user wania1] [--code-dataset rumooz-code-m4]
    kaggle kernels push -p D:\\rumooz\\kaggle_upload\\kernel_m6a_m3proto --accelerator NvidiaTeslaT4

All private, GPU T4 x2 (train_grid / kaggle_pipeline: 4 worker processes, 2 per GPU), Internet ON (OpenHands
checkpoint download for the include_stgcn config). The ASL checkpoint comes from the attached
<pretrain-owner>/rumooz-m4-asl-pretrain output (kaggle_train.py --own-checkpoint asl_stgcn). Every line of the
console goes to the notebook log and /kaggle/working/m6a_console.log (the M5 notebook runner).
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_upload"
_spec = importlib.util.spec_from_file_location("m5k", ROOT / "scripts" / "m5_kaggle_kernels.py")
M5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M5)

FIND_CODE = '''import glob, os, zipfile
LEVELS = ("", "*/", "*/*/", "*/*/*/")
hits = sorted(h for d in LEVELS for e in ("", "*/")
              for h in glob.glob(f"/kaggle/input/{d}CODE_SLUG/{e}scripts/kaggle_train.py"))
SCRIPT = hits[0]
CODE_ROOT = os.path.dirname(os.path.dirname(SCRIPT))
print("script", SCRIPT, "| code commit", open(os.path.join(CODE_ROOT, "GIT_COMMIT")).read().strip()
      if os.path.exists(os.path.join(CODE_ROOT, "GIT_COMMIT")) else "?", flush=True)
'''

SUMMARY = '''import glob, os
for p in sorted(glob.glob("/kaggle/working/results/**/aggregate.md", recursive=True)) + \\
        sorted(glob.glob("/kaggle/working/results/*summary.md")):
    print("==", p)
    print(open(p, encoding="utf-8").read())
'''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", default="wania1")
    ap.add_argument("--data-owner", help="owner of the code / landmarks datasets (default --user)")
    ap.add_argument("--pretrain-owner", help="owner of rumooz-m4-asl-pretrain (default --user)")
    ap.add_argument("--code-dataset", default="rumooz-code-m4")
    ap.add_argument("--budgets", default="200 400 600")
    ap.add_argument("--workers", default="auto")
    a = ap.parse_args()
    u, do, po = a.user, a.data_owner or a.user, a.pretrain_owner or a.user
    find = FIND_CODE.replace("CODE_SLUG", a.code_dataset)
    setup = M5.SETUP.replace("m5_console.log", "m6a_console.log")

    def meta(slug: str) -> dict:
        return {"id": f"{u}/{slug}", "title": slug, "code_file": "kaggle_train.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
                "dataset_sources": [f"{do}/{a.code_dataset}", f"{do}/rumooz-psl-landmarks"],
                "competition_sources": [], "kernel_sources": [f"{po}/rumooz-m4-asl-pretrain"]}

    workers = "4" if a.workers == "auto" else a.workers  # train_grid takes an int (2 per T4, as M5's 'auto')
    M5.write(OUT / "kernel_m6a_m3proto", meta("rumooz-m6a-m3proto"), M5.notebook([
        M5.cell("# Rumooz M6a step 1: asl_stgcn + stgcn_scratch, M3 protocol, weights saved (Hassan check)\n\n"
                "configs/experiments/m6a_m3proto.yaml = m4_grid.yaml + save_checkpoint, shots 1 / 2, seeds 0-2, "
                "200 epochs. Output: /kaggle/working/results/m6a_m3proto/ (incl. <run>__model.pt).", "markdown"),
        M5.cell(setup), M5.cell(find),
        M5.cell(f'run(f"python -u {{SCRIPT}} --grid-only --config configs/experiments/m6a_m3proto.yaml '
                f'--own-checkpoint asl_stgcn --workers {workers}")\n'),
        M5.cell(SUMMARY)]))
    for rung in ("B", "C"):
        cond = f"asl_stgcn_{rung}"
        cmd = (f'run(f"python -u {{SCRIPT}} --stage all --budgets {a.budgets} --own-checkpoint asl_stgcn --tag m6a '
               f'--pilot-config configs/experiments/m6a_pilot.yaml --grid-config configs/experiments/m6a_grid.yaml '
               f'--conditions {cond} --workers {a.workers}")\n')
        M5.write(OUT / f"kernel_m6a_asl_{rung}", meta(f"rumooz-m6a-asl-{rung.lower()}"), M5.notebook([
            M5.cell(f"# Rumooz M6a: {cond} (M5 rung {rung} on the ASL-pretrained ST-GCN)\n\n"
                    f"Pilot: budgets {a.budgets} x seeds 0-1, 1-shot, scored on the held-out dictionary take (never "
                    "HFAD); grid at the chosen budget: shots 1 / 2 x seeds 0-2, HFAD all / full / clean, weights "
                    "saved. Configs: configs/experiments/m6a_pilot.yaml / m6a_grid.yaml.", "markdown"),
            M5.cell(setup), M5.cell(find), M5.cell(cmd), M5.cell(SUMMARY)]))


if __name__ == "__main__":
    main()
