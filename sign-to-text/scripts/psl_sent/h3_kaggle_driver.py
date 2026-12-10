"""rumooz-psl-sent-h3: stage H, part 3 of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 70): stage D's sentence model with
the three old HFAD people held out by person and the new people's clips added.

STAGE "train"      (two GPUs, no internet): the runs of RUNS, two at a time. The FROZEN stage-B/D code archive
                   (psl_sent_b_code*.bin of B_DATASET, the file's SHA-256 checked) is unpacked, and only the three
                   stage-H files of H_FILES are copied into it. h3_train_run.py calls d_train_run.py's own run.
STAGE "rehearsal"  (CPU): the same path with REHEARSAL_STEPS steps and small batches, the REAL model and ALL the
                   training data loaded, every test decoded. Never scored.

Inputs under /kaggle/input:
  H_DATASET (alifsayali/rumooz-psl-sent-h-data): psl_sent_h_code*.bin (h_manifest.json checked after unpacking)
  B_DATASET (alifsayali/rumooz-psl-sent-b-data): the code archive, the stage-B pack and the extra pack (SHA-256)
  the output of the pack kernel: the new pack, checked against its .sha256 file
Private kernels, private output. The new pack and every model stay out of git.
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

STAGE = "rehearsal"                         # "rehearsal" or "train"
H_DATASET, B_DATASET = "rumooz-psl-sent-h-data", "rumooz-psl-sent-b-data"
H_CODE_GLOB, H_MANIFEST = "psl_sent_h_code*.bin", "h_manifest.json"
B_CODE_GLOB, B_CODE_SHA256 = "psl_sent_b_code*.bin", "9eb12215412a4c6faabe71c7f5b19d939d6dd3c56d426d98d7c4e9a359c49a63"
H_PACK, H_PACK_SHA256 = "psl_sent_h_points_v1.npz", "4741564b8ecf2484f77010088496de7e259c676bc41724b33f590558e6ffc248"
B_PACK, B_PACK_SHA256 = "psl_sent_b_points_v1.npz", "3f8f5db0c21f35c4e98c5f506aa24e19db0bd5cbeedeea78407c36b1e3955ed5"
E_PACK, E_PACK_SHA256 = "psl_sent_d_extra_v1.npz", "c7c0f34ba63d37eada18e7d08e3af10608d70571b55cbc7660526e135c5023ba"
N = 13829
STEPS, BATCH, MAX_LEN, WORKERS, N_SENTENCES = 4 * N, 32, 600, 2, 500000
RUNS = ["w5", "w5s10", "w1", "w5s5"]        # arms of h3_data.ARMS, the two read first go first
REHEARSAL_RUNS = ["w1", "w5s5", "w5s10"]
REHEARSAL_STEPS, REHEARSAL_BATCH = 20, 8
H_FILES = ["rumooz_ml/psl_sent/h_data.py", "rumooz_ml/psl_sent/h3_data.py", "scripts/psl_sent/h3_train_run.py"]
POOL_DIR, D_POOL_DIR, PIECES = "configs/psl_sent/c_pools", "configs/psl_sent/d_pools", "data/manifests/psl_c_pieces.csv"
NEED = ["configs/psl_sent/b_vocab.json", "configs/psl_sent/d_vocab.json", "configs/psl_sent/d_words.csv",
        "configs/psl_sent/d_signers.json", "configs/psl_sent/b_folds/b_sets.json", "configs/psl_sent/b_folds/b_test2.json",
        "configs/psl_sent/b_folds/b_test5.json", "configs/psl_sent/cslr_glosses.csv", "data/manifests/psl_word_table.csv",
        PIECES, "scripts/psl_sent/d_train_run.py", "scripts/psl_sent/c_train_run.py", "scripts/psl_sent/b_train_run.py",
        "scripts/psl_sent/b_sentence_pool.py", "rumooz_ml/psl_sent/c_compose.py", "rumooz_ml/psl_sent/d_compose.py",
        "rumooz_ml/psl_sent/d_data.py", f"{POOL_DIR}/b_pool_seed0.json.gz"] + [
        f"{D_POOL_DIR}/b_pool_seed{s}.json.gz" for s in (2, 3, 4)]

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


say(f"STAGE {STAGE}; python {sys.version.split()[0]}; cpus {os.cpu_count()}")
if STAGE not in ("rehearsal", "train"):
    stop(f"unknown STAGE {STAGE!r}")
REH = STAGE == "rehearsal"
import torch  # noqa: E402

say(f"torch {torch.__version__}, cuda {torch.cuda.is_available()}, gpus {torch.cuda.device_count()}")
if not REH and torch.cuda.device_count() < 1:
    stop("NO GPU in this session")
slots = ["cpu"] if REH else [f"cuda:{i}" for i in range(torch.cuda.device_count())]

# ---- the stage-H code archive (manifest checked)
hc = find_all(H_CODE_GLOB, H_DATASET)
if len(hc) != 1:
    stop(f"expected one stage-H code archive, found {hc}")
code_h = os.path.join(W, "code_h")
with zipfile.ZipFile(hc[0]) as zf:
    zf.extractall(code_h)
h_man = json.load(open(os.path.join(code_h, H_MANIFEST), encoding="utf-8"))
bad = [p for p, h in h_man["files"].items() if not os.path.isfile(os.path.join(code_h, p))
       or sha256(os.path.join(code_h, p)) != h]
if bad or any(f not in h_man["files"] for f in H_FILES):
    stop(f"the stage-H code archive does not match its manifest: {bad}; needs {H_FILES}")

# ---- the frozen stage-B/D code archive (the whole file by SHA-256), the packs
bz = find_all(B_CODE_GLOB, B_DATASET)
b_points, extra, h_pack = one(B_PACK, B_DATASET), one(E_PACK, B_DATASET), one(H_PACK)
say(f"inputs: stage-B/D code {bz}; stage-B pack {b_points}; extra pack {extra}; new pack {h_pack}")
if not (len(bz) == 1 and b_points and extra and h_pack):
    stop("an input is missing (see the line above)")
for p, want in ((bz[0], B_CODE_SHA256), (b_points, B_PACK_SHA256), (extra, E_PACK_SHA256)):
    got = sha256(p)
    if got != want:
        stop(f"{p} is not the expected file: SHA-256 {got}, expected {want}")
sha_file = h_pack + ".sha256"
h_sha = sha256(h_pack)
if not os.path.isfile(sha_file) or open(sha_file).read().split()[0] != h_sha or h_sha != H_PACK_SHA256:
    stop(f"{h_pack}: SHA-256 {h_sha} does not match its .sha256 file or the expected {H_PACK_SHA256}")
say(f"new pack sha256 {h_sha}, {os.path.getsize(h_pack)} bytes")
code = os.path.join(W, "code")
if os.path.exists(code):
    shutil.rmtree(code)
with zipfile.ZipFile(bz[0]) as zf:
    zf.extractall(code)
missing = [p for p in NEED if not os.path.isfile(os.path.join(code, p))]
if missing:
    stop(f"files missing in the stage-B/D code archive: {missing}")
for rel in H_FILES:                          # the only files added to the frozen code
    src, dst = os.path.join(code_h, rel), os.path.join(code, rel)
    if os.path.exists(dst):
        stop(f"{rel} already exists in the stage-B/D archive")
    shutil.copyfile(src, dst)
    if sha256(dst) != h_man["files"][rel]:
        stop(f"{rel}: the copy differs from the stage-H manifest")
say(f"stage-H files copied into the stage-B/D code: {H_FILES}")
out = os.path.join(W, "psl_sent_h3_rehearsal" if REH else "psl_sent_h3_runs")
os.makedirs(os.path.join(out, "logs"), exist_ok=True)
steps = REHEARSAL_STEPS if REH else STEPS
batch = REHEARSAL_BATCH if REH else BATCH


def run_name(arm):
    return f"H3_{arm}_HFAD3_{steps}"


def h3_cmd(arm, device):
    name = run_name(arm)
    cmd = [py, "-I", "-u", os.path.join(code, "scripts", "psl_sent", "h3_train_run.py"), "--h-pack", h_pack,
           "--h3-arm", arm, "--arm", "D1", "--set", "ALL", "--seed", "0", "--steps", str(steps), "--name", name,
           "--batch", str(batch), "--max-len", str(MAX_LEN), "--workers", str(WORKERS), "--device", device,
           "--points", b_points, "--extra", extra, "--pool-dir", os.path.join(code, POOL_DIR),
           "--d-pool-dir", os.path.join(code, D_POOL_DIR), "--n-sentences", str(N_SENTENCES),
           "--pieces", os.path.join(code, PIECES), "--log-every", "1" if REH else "50",
           "--out", os.path.join(out, name)]
    return cmd, code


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


arms = REHEARSAL_RUNS if REH else RUNS
jobs = [(run_name(arm), (lambda dev, arm=arm: h3_cmd(arm, dev))) for arm in arms]
rcs = run_queue(jobs)
for name, _ in jobs:
    dj = os.path.join(out, name, "decoded.jsonl")
    if os.path.isfile(dj):
        t = {}
        for line in open(dj, encoding="utf-8"):
            r = json.loads(line)
            if r["ref"] is None:
                continue
            b = t.setdefault(r["test"], [0, 0])
            b[0] += 1
            b[1] += list(r["hyp"]) == list(r["ref"])
        say(f"{name}: exactly right " + "; ".join(f"{k} {v[1]}/{v[0]}" for k, v in sorted(t.items())))
    hj = os.path.join(out, name, "h3_run.json")
    if os.path.isfile(hj):
        h = json.load(open(hj))
        say(f"{name}: word clips added {h.get('h_word_clips')} by person {h.get('h_word_clips_by_person')}; sentence "
            f"clips added {h.get('h_sentence_clips')} of {sorted((h.get('h_sentences_trained') or {}))}; held-out "
            f"word clips taken out {h.get('b_held_word_clips')}")
saved = sorted(glob.glob(os.path.join(out, "*", "model.pt")))
say(f"model files: {[(os.path.basename(os.path.dirname(m)), os.path.getsize(m)) for m in saved]}")
if REH:
    for m in saved:
        os.remove(m)
ok = bool(rcs) and all(v == 0 for v in rcs.values())
say(f"all done: {rcs}; {(time.time() - T0) / 3600:.2f} h; {'ALL RUNS OK' if ok else 'A RUN FAILED'}")
with open(os.path.join(out, "h3_status.json"), "w", encoding="utf-8") as f:      # read on the laptop: the session
    json.dump({"stage": STAGE, "exit_codes": rcs, "all_ok": ok,                  # itself ends with exit 0 so that
               "hours": round((time.time() - T0) / 3600, 2)}, f, indent=1)        # its output is kept either way
shutil.rmtree(code_h, ignore_errors=True)
shutil.rmtree(code, ignore_errors=True)
sys.exit(0)
