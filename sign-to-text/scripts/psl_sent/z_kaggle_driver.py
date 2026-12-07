"""rumooz-psl-sent-z: stage Z of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 63: a starting model from ASL Citizen).

STAGE "pack"       (CPU, no internet): the batch files of the ten kernels rumooz-aslc-extract-s0..s9 (attached as
                   kernel sources) -> /kaggle/working/psl_sent_z/psl_sent_z_aslc_v1.npz, its manifest and
                   z_outputs.json (scripts/psl_sent/z_pack_aslc.py of the stage-Z code archive).
STAGE "train"      (two GPUs): Z0a and Z0b side by side (z_train_run.py), then the stage-X runs of Z_X_RUNS with the
                   FROZEN stage-X code archive, unchanged, and a stage-Z starting model in place of P0_pre
                   (x_train_run.py --any-init-model; two at a time). One session, so the GPU queue is waited once.
STAGE "rehearsal"  (CPU): the same path as "train" with REHEARSAL_STEPS steps, small batches and a few test clips,
                   with ALL the training data loaded. Never scored; the model files are deleted.

Inputs under /kaggle/input:
  Z_DATASET (alifsayali/rumooz-psl-sent-z-data): psl_sent_z_code*.bin (z_manifest.json checked after unpacking)
  pack: the outputs of rumooz-aslc-extract-s0..s9 (aslc_s<k>of10_b<j>.npz, train.csv, val.csv, test.csv)
  train / rehearsal: the output of the pack kernel (the pack and z_outputs.json), the GISLR pack
        (rumooz-psl-sent-p-gislr-prep), the INCLUDE pack (rumooz-psl-sent-p-data) and the stage-X inputs
        (rumooz-psl-sent-b-data, -k-data, -x-data), found and checked as scripts/psl_sent/x_kaggle_driver.py does.
ASL Citizen: research use only, no sharing (Microsoft Research licence). Private kernels, private output.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

STAGE = "pack"                              # "pack", "rehearsal" or "train"
Z_DATASET = "rumooz-psl-sent-z-data"
Z_CODE_GLOB, Z_MANIFEST = "psl_sent_z_code*.bin", "z_manifest.json"
Z_PACK, Z_OUTPUTS = "psl_sent_z_aslc_v1.npz", "z_outputs.json"
N_BATCH_FILES = 210                         # ten parts of 21 batches
GISLR_PACK, INCLUDE_PACK = "psl_sent_p_gislr_v1.npz", "psl_sent_p_include_v1.npz"
B_DATASET, K_DATASET, X_DATASET = "rumooz-psl-sent-b-data", "rumooz-psl-sent-k-data", "rumooz-psl-sent-x-data"
X_CODE_GLOB, X_MANIFEST = "psl_sent_x_code*.bin", "x_manifest.json"
K_PACK = "psl_sent_k_points_v1.npz"
B_PACK, B_PACK_SHA256 = "psl_sent_b_points_v1.npz", "3f8f5db0c21f35c4e98c5f506aa24e19db0bd5cbeedeea78407c36b1e3955ed5"
E_PACK, E_PACK_SHA256 = "psl_sent_d_extra_v1.npz", "c7c0f34ba63d37eada18e7d08e3af10608d70571b55cbc7660526e135c5023ba"
D_MODEL_SHA256 = "69dda0de2e4f1feec2c60f22aa50d581bbf67acf5f671b202d2cb7a468924e59"    # D1_ALL_seed0_8N/model.pt
STEPS, BATCH, MAX_LEN, WORKERS = 27658, 32, 600, 2
Z_X_RUNS = [("a", "HFAD3"), ("b", "HFAD3"), ("a", "ALL"), ("b", "ALL")]      # (starting model, held-out)
REHEARSAL_STEPS, REHEARSAL_BATCH, REHEARSAL_TEST_CLIPS = 20, 8, 40

T0 = time.time()
W = "/kaggle/working"
os.environ["PYTHONUNBUFFERED"] = "1"
py = sys.executable


def say(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def stop(msg):
    say("STOP: " + msg)
    sys.exit(3)


def find_all(pattern, prefer=""):
    hits = sorted(glob.glob("/kaggle/input/**/" + pattern, recursive=True))
    return [h for h in hits if f"/{prefer}/" in h] + [h for h in hits if f"/{prefer}/" not in h]


def one(pattern, prefer=""):
    return (find_all(pattern, prefer) or [None])[0]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def unpack(archive, manifest, dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dst)
        names = sorted(n for n in zf.namelist() if not n.endswith("/"))
    mp = os.path.join(dst, manifest)
    if not os.path.isfile(mp):
        stop(f"{manifest} missing in {archive}")
    man = json.load(open(mp, encoding="utf-8"))
    bad = [p for p, h in man["files"].items() if not os.path.isfile(os.path.join(dst, p))
           or sha256(os.path.join(dst, p)) != h]
    other = sorted(set(names) - set(man["files"]) - {manifest})
    if bad or other:
        stop(f"{archive} does not match its manifest: wrong or missing {bad}; not listed {other}")
    say(f"unpacked {len(names)} files of {archive} -> {dst}; manifest checked")


say(f"STAGE {STAGE}; python {sys.version.split()[0]}; cpus {os.cpu_count()}")
if STAGE not in ("pack", "rehearsal", "train"):
    stop(f"unknown STAGE {STAGE!r}")
zc = find_all(Z_CODE_GLOB, Z_DATASET)
if len(zc) != 1:
    stop(f"expected one stage-Z code archive, found {zc}")
code_z = os.path.join(W, "code_z")
unpack(zc[0], Z_MANIFEST, code_z)
zs = os.path.join(code_z, "scripts", "psl_sent")

# ------------------------------------------------------------------ pack
if STAGE == "pack":
    files = find_all("aslc_s*of10_b*.npz")
    names = [os.path.basename(f) for f in files]
    say(f"batch files: {len(files)} ({len(set(names))} different names); expected {N_BATCH_FILES}")
    if len(set(names)) != len(names):
        stop("a batch file name occurs twice under /kaggle/input")
    if len(files) != N_BATCH_FILES:
        stop(f"{len(files)} batch files, expected {N_BATCH_FILES}: a part is missing or incomplete "
             f"(per part: { {k: sum(1 for n in names if n.startswith(f'aslc_s{k}of10_')) for k in range(10)} })")
    tr = one("train.csv")
    if not tr or not all(os.path.isfile(os.path.join(os.path.dirname(tr), f)) for f in ("val.csv", "test.csv")):
        stop("the split files are missing")
    out = os.path.join(W, "psl_sent_z")
    os.makedirs(out, exist_ok=True)
    rc = subprocess.call([py, "-I", "-u", os.path.join(zs, "z_pack_aslc.py"), "--batches", "/kaggle/input",
                          "--splits", os.path.dirname(tr),
                          "--p-outputs", os.path.join(code_z, "configs", "psl_sent", "p_outputs.json"),
                          "--outputs", os.path.join(out, Z_OUTPUTS), "--out", os.path.join(out, Z_PACK)], cwd=code_z)
    say(f"pack rc={rc} after {(time.time() - T0) / 60:.1f} min; files: "
        f"{[(f, os.path.getsize(os.path.join(out, f))) for f in sorted(os.listdir(out))]}")
    shutil.rmtree(code_z, ignore_errors=True)
    sys.exit(rc)

# ------------------------------------------------------------------ train / rehearsal
import torch  # noqa: E402

REH = STAGE == "rehearsal"
say(f"torch {torch.__version__}, cuda {torch.cuda.is_available()}, gpus {torch.cuda.device_count()}")
if not REH and torch.cuda.device_count() < 1:
    stop("NO GPU in this session")
slots = ["cpu"] if REH else [f"cuda:{i}" for i in range(torch.cuda.device_count())]


def by_sha(want, prefer):
    for pat in ("*.pt", "*.bin"):
        for p in find_all(pat, prefer):
            if os.path.getsize(p) > 1_000_000 and sha256(p) == want:
                return p
    return None


z_pack, z_outputs = one(Z_PACK), one(Z_OUTPUTS)
gislr, include = one(GISLR_PACK), one(INCLUDE_PACK)
xz = find_all(X_CODE_GLOB, X_DATASET)
k_points, b_points, extra = one(K_PACK, K_DATASET), one(B_PACK, B_DATASET), one(E_PACK, B_DATASET)
d_model = by_sha(D_MODEL_SHA256, B_DATASET)
say(f"inputs: ASL Citizen pack {z_pack}; outputs {z_outputs}; GISLR pack {gislr}; INCLUDE pack {include}; stage-X "
    f"code {xz}; stage-B pack {b_points}; extra pack {extra}; PakSign pack {k_points}; D1 model {d_model}")
if not (z_pack and z_outputs and gislr and include and len(xz) == 1 and k_points and b_points and extra and d_model):
    stop("an input is missing (see the line above)")
for p, want in ((b_points, B_PACK_SHA256), (extra, E_PACK_SHA256)):
    if sha256(p) != want:
        stop(f"{p} is not the expected file (SHA-256)")
code_x = os.path.join(W, "code_x")
unpack(xz[0], X_MANIFEST, code_x)
out = os.path.join(W, "psl_sent_z_rehearsal" if REH else "psl_sent_z_runs")
os.makedirs(os.path.join(out, "logs"), exist_ok=True)
steps = REHEARSAL_STEPS if REH else STEPS
batch = REHEARSAL_BATCH if REH else BATCH


def z_cmd(arm, device):
    packs = [z_pack] + ([gislr, include] if arm == "b" else [])
    cmd = [py, "-I", "-u", os.path.join(zs, "z_train_run.py"), "--arm", arm, "--packs", *packs, "--outputs", z_outputs,
           "--steps", str(steps), "--batch", str(batch), "--max-len", str(MAX_LEN), "--workers", str(WORKERS),
           "--device", device, "--out", os.path.join(out, f"Z0{arm}")]
    if REH:
        cmd += ["--check-limit", str(REHEARSAL_TEST_CLIPS), "--log-every", "1"]
    return cmd, code_z


def x_cmd(arm, held, device):
    cfg = os.path.join(code_x, "configs", "psl_sent")
    name = f"X1_z0{arm}_{held}_{steps}"
    cmd = [py, "-I", "-u", os.path.join(code_x, "scripts", "psl_sent", "x_train_run.py"), "--part", "x1",
           "--steps", str(steps), "--name", name, "--batch", str(batch), "--max-len", str(MAX_LEN), "--device", device,
           "--workers", str(WORKERS), "--points", b_points, "--extra", extra, "--k-points", k_points,
           "--k-splits", os.path.join(cfg, "k_splits.json"), "--vocab", os.path.join(cfg, "b_vocab.json"),
           "--d-vocab", os.path.join(cfg, "d_vocab.json"), "--words", os.path.join(cfg, "d_words.csv"),
           "--signers", os.path.join(cfg, "d_signers.json"), "--folds-dir", os.path.join(cfg, "b_folds"),
           "--halves-config", os.path.join(cfg, "x_halves.json"),
           "--p0-model", os.path.join(out, f"Z0{arm}", "model.pt"), "--any-init-model", "--d-model", d_model,
           "--log-every", "1" if REH else "50", "--out", os.path.join(out, name), "--arm", "p0", "--held-out", held]
    if held == "ALL":
        cmd += ["--save-model"]
    if REH:
        cmd += ["--max-test-clips", str(REHEARSAL_TEST_CLIPS)]
    return cmd, code_x


def run_queue(jobs):
    """jobs: [(name, lambda device: (cmd, cwd))]; one per slot at a time; -> {name: rc}."""
    todo, live, rcs = list(jobs), {}, {}
    while todo or live:
        for dev in slots:
            if dev not in live and todo:
                name, make = todo.pop(0)
                cmd, cwd = make(dev)
                log = open(os.path.join(out, "logs", f"{name}.log"), "w")
                say(f"[start] {name} on {dev}: {' '.join(cmd)}")
                live[dev] = (name, subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT), log, time.time())
        time.sleep(15)
        for dev in list(live):
            name, p, log, t = live[dev]
            if p.poll() is not None:
                log.close()
                rcs[name] = p.returncode
                tail = open(os.path.join(out, "logs", f"{name}.log"), errors="replace").read().splitlines()[-3:]
                say(f"[end] {name}: exit {p.returncode} after {(time.time() - t) / 60:.1f} min | " + " | ".join(x[:300] for x in tail))
                del live[dev]
    return rcs


rcs = run_queue([(f"Z0{arm}", (lambda dev, arm=arm: z_cmd(arm, dev))) for arm in ("a", "b")])
for arm in ("a", "b"):
    cj = os.path.join(out, f"Z0{arm}", "check.json")
    if os.path.isfile(cj):
        c = json.load(open(cj))
        say(f"Z0{arm} check (NOT a PSL result): " + "; ".join(
            f"{k}: top-1 {v['top1_correct']}/{v['clips']} = {100 * v['top1']:.1f} %, top-5 {100 * v['top5']:.1f} %"
            for k, v in c.items() if isinstance(v, dict)))
ok = [arm for arm in ("a", "b") if rcs.get(f"Z0{arm}") == 0 and os.path.isfile(os.path.join(out, f"Z0{arm}", "model.pt"))]
jobs = [(f"X1_z0{arm}_{held}_{steps}", (lambda dev, arm=arm, held=held: x_cmd(arm, held, dev)))
        for arm, held in Z_X_RUNS if arm in ok]
if REH:
    jobs = jobs[:2] + [j for j in jobs[2:] if "_ALL_" in j[0]][:1]
rcs.update(run_queue(jobs))
for name, _ in jobs:
    dj = os.path.join(out, name, "decoded.jsonl")
    if os.path.isfile(dj):
        t = {}
        for line in open(dj, encoding="utf-8"):
            r = json.loads(line)
            b = t.setdefault(r["test"], [0, 0])
            b[0] += 1
            b[1] += int(r["rank"]) == 1
        say(f"{name}: " + "; ".join(f"{k} {v[1]}/{v[0]}" for k, v in t.items()))
saved = sorted(glob.glob(os.path.join(out, "*", "model.pt")))
say(f"model files: {[(os.path.basename(os.path.dirname(m)), os.path.getsize(m)) for m in saved]}")
if REH:
    for m in saved:
        os.remove(m)
say(f"all done: {rcs}; {(time.time() - T0) / 3600:.2f} h")
shutil.rmtree(code_z, ignore_errors=True)
shutil.rmtree(code_x, ignore_errors=True)
sys.exit(0 if rcs and all(v == 0 for v in rcs.values()) else 3)
