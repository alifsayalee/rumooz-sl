r"""Write the FDMSE-plan Kaggle kernel folders (kernel-metadata.json + script) under kaggle_upload/fdmse/<user>/
(git-ignored). Plan: docs/ml/FDMSE_PRETRAIN_PLAN.md. Wrapper = scripts/m6_kaggle_kernels.py's (heartbeat every 2 min,
m6_progress.json, fail fast without GPU / internet, hard stop before Kaggle's 12 h).

    .venv\Scripts\python scripts\fdmse_kaggle_kernels.py --user alifsayali     # j2, j2-s1, fine-tuning
    .venv\Scripts\python scripts\fdmse_kaggle_kernels.py --user wania1         # j-s1, a120
    kaggle kernels push -p D:\rumooz\kaggle_upload\fdmse\<user>\<folder> --accelerator NvidiaTeslaT4

Pretraining kernels (one step each, so the whole session is the pretraining budget; --fixed-epochs: exactly 120
epochs, a session that hits the hard stop is resumed by pushing again with --resume-kernel SLUG=OWNER/SLUG):
  rumooz-fdmse-j2      (alifsayali) GISLR + INCLUDE x3 + FDMSE (auto-fdmse), seed 0, j2_stgcn
  rumooz-fdmse-j2-s1   (alifsayali) the same, seed 1, j2_s1_stgcn
  rumooz-fdmse-j-s1    (wania1)     GISLR + INCLUDE x3 (= J), seed 1, j_s1_stgcn
  rumooz-fdmse-a120    (wania1)     GISLR only, J's recipe, seed 0, a120_stgcn
Fine-tuning kernel (alifsayali, after Addendum 2 of the plan): rumooz-fdmse-ft = scripts/fdmse_kaggle_run.py on
configs/experiments/fdmse/fdmse_grid.yaml with the seven checkpoints attached.
FDMSE-derived data (the rumooz-fdmse-prep dataset) exists only on alifsayali; all kernels and datasets are private.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_upload" / "fdmse"

_spec = importlib.util.spec_from_file_location("m6_kaggle_kernels", ROOT / "scripts" / "m6_kaggle_kernels.py")
m6k = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m6k)

PRETRAIN = "scripts/asl_pretrain.py"
J_RECIPE = ["--epochs", "120", "--fixed-epochs", "--patience", "1000", "--split-seed", "0",
            "--aug-preset", "m5", "--optimizer", "adamw", "--weight-decay", "0.05", "--label-smoothing", "0.1",
            "--resume", "auto", "--require-gpu", "--hard-stop-h", "{HS}"]
ARMS = {  # slug: (account, ckpt name, --prepared, --repeat, seed)
    "rumooz-fdmse-j2": ("alifsayali", "j2_stgcn", ["auto", "auto-include", "auto-fdmse"], ["1", "3", "1"], 0),
    "rumooz-fdmse-j2-s1": ("alifsayali", "j2_s1_stgcn", ["auto", "auto-include", "auto-fdmse"], ["1", "3", "1"], 1),
    "rumooz-fdmse-j-s1": ("wania1", "j_s1_stgcn", ["auto", "auto-include"], ["1", "3"], 1),
    "rumooz-fdmse-a120": ("wania1", "a120_stgcn", ["auto"], ["1"], 0),
}


def pretrain_steps(name: str, prepared: list[str], repeat: list[str], seed: int) -> list[dict]:
    return [{"name": f"pretrain_{name}", "script": PRETRAIN, "min_h": 0.5,
             "args": ["--prepared", *prepared, "--repeat", *repeat, "--seed", str(seed), "--ckpt-name", name,
                      "--out", f"/kaggle/working/fdmse_{name}_pretrain", *J_RECIPE]}]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True, choices=["alifsayali", "wania1"])
    ap.add_argument("--code-dataset", default="rumooz-code-fdmse", help="code dataset slug (owned by --user)")
    ap.add_argument("--gislr-prep-kernel", help="OWNER/SLUG of the kernel output with the GISLR asl_prep chunks "
                                                "(default: alifsayali/rumooz-m6-gislr-prep, wania1/rumooz-m4-asl-prep)")
    ap.add_argument("--resume-kernel", action="append", default=[],
                    help="SLUG=OWNER/SLUG: attach an earlier output of that kernel (pretraining resume)")
    ap.add_argument("--ckpt-source", action="append", default=[],
                    help="fine-tuning: extra kernel output (OWNER/SLUG) or dataset (dataset:OWNER/SLUG) with checkpoints")
    ap.add_argument("--hard-stop-h", type=float, default=11.0)
    ap.add_argument("--out", help="folder for the kernel folders (default kaggle_upload/fdmse/<user>)")
    a = ap.parse_args(argv)
    u = a.user
    out = Path(a.out) if a.out else OUT / u
    prep_kernel = a.gislr_prep_kernel or {"alifsayali": "alifsayali/rumooz-m6-gislr-prep",
                                          "wania1": "wania1/rumooz-m4-asl-prep"}[u]
    resume = dict(r.split("=", 1) for r in a.resume_kernel)
    code = f"{u}/{a.code_dataset}"

    def meta(slug: str, datasets: list[str], kernels: list[str]) -> dict:
        return {"id": f"{u}/{slug}", "title": slug, "code_file": f"{slug.replace('-', '_')}.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
                "dataset_sources": datasets, "competition_sources": [],
                "kernel_sources": kernels + ([resume[slug]] if slug in resume else [])}

    for slug, (owner, name, prepared, repeat, seed) in ARMS.items():
        if owner != u:
            continue
        data = [code, f"{u}/rumooz-include-prep"] if "auto-include" in prepared else [code]
        if "auto-fdmse" in prepared:
            data.append(f"{u}/rumooz-fdmse-prep")
        m6k.write_kernel(out / slug, meta(slug, data, [prep_kernel]), pretrain_steps(name, prepared, repeat, seed),
                         ["/kaggle/working/fdmse_*_pretrain/summary.md"], a.code_dataset, gpu=True,
                         hard_stop_h=a.hard_stop_h)
    if u == "alifsayali":
        ck_data = [s.split(":", 1)[1] for s in a.ckpt_source if s.startswith("dataset:")]
        ck_kern = [s for s in a.ckpt_source if not s.startswith("dataset:")]
        data = [code, f"{u}/rumooz-psl-landmarks", f"{u}/rumooz-paksign-data", *ck_data]
        steps = [{"name": "grid_fdmse", "script": "scripts/fdmse_kaggle_run.py", "min_h": 0.5,
                  "args": ["--workers", "4", "--hard-stop-h", "{HS}"]}]
        m6k.write_kernel(out / "rumooz-fdmse-ft", meta("rumooz-fdmse-ft", data, ck_kern), steps,
                         ["/kaggle/working/results/fdmse_grid/aggregate.md"], a.code_dataset, gpu=True,
                         hard_stop_h=a.hard_stop_h)


if __name__ == "__main__":
    main()
