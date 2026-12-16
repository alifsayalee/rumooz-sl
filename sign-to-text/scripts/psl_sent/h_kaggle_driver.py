"""rumooz-psl-sent-h: stage H of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 66: HFAD words from seven people and four
cameras).

STAGE "pack"       (CPU, INTERNET ON): the 28 archives of the public release are fetched one by one, read in place and
                   deleted; the two we already hold are only compared with the frozen stage-B pack; the other 26 go
                   into /kaggle/working/psl_sent_h/psl_sent_h_points_v1.npz (scripts/psl_sent/h_fetch_pack.py of the
                   stage-H code archive). Points only.
STAGE "train"      (two GPUs, no internet): the runs of H1_RUNS (RUNSET "h1", Addendum 66) or H2_RUNS (RUNSET "h2",
                   Addendum 69: the signer curve, --h-people) or H4_RUNS (RUNSET "h4", Addendum 74: variants of
                   H1_front_HFAD3 through h4_train_run.py), two at a time: the FROZEN stage-X code archive,
                   unpacked and checked, plus the two stage-H files copied into it (h_data.py, h_train_run.py).
                   h_train_run.py calls x_train_run.py's own run with clips of the new pack added.
STAGE "rehearsal"  (CPU): the same path as "train" with REHEARSAL_STEPS steps, small batches and a few test clips,
                   with ALL the training data loaded. Never scored; the model files are deleted.

Inputs under /kaggle/input:
  H_DATASET (alifsayali/rumooz-psl-sent-h-data): psl_sent_h_code*.bin (h_manifest.json checked after unpacking)
  B_DATASET (alifsayali/rumooz-psl-sent-b-data): the stage-B pack (SHA-256 checked); train: also the extra pack
  train / rehearsal: the output of the pack kernel (the new pack, checked against its .sha256 file), K_DATASET (the
        PakSign pack, decoded only), X_DATASET (the frozen stage-X code archive and P0_pre's model, by SHA-256).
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

STAGE = "pack"                              # "pack", "rehearsal" or "train"
H_DATASET, B_DATASET, K_DATASET, X_DATASET = ("rumooz-psl-sent-h-data", "rumooz-psl-sent-b-data",
                                              "rumooz-psl-sent-k-data", "rumooz-psl-sent-x-data")
H_CODE_GLOB, H_MANIFEST = "psl_sent_h_code*.bin", "h_manifest.json"
X_CODE_GLOB, X_MANIFEST = "psl_sent_x_code*.bin", "x_manifest.json"
H_PACK = "psl_sent_h_points_v1.npz"
K_PACK = "psl_sent_k_points_v1.npz"
B_PACK, B_PACK_SHA256 = "psl_sent_b_points_v1.npz", "3f8f5db0c21f35c4e98c5f506aa24e19db0bd5cbeedeea78407c36b1e3955ed5"
E_PACK, E_PACK_SHA256 = "psl_sent_d_extra_v1.npz", "c7c0f34ba63d37eada18e7d08e3af10608d70571b55cbc7660526e135c5023ba"
D_MODEL_SHA256 = "69dda0de2e4f1feec2c60f22aa50d581bbf67acf5f671b202d2cb7a468924e59"    # D1_ALL_seed0_8N/model.pt
P0_MODEL_SHA256 = "66b83df6d73d9f8db877c9ece9e5cece6a4f0353db760ed84ee5d298115ab9f2"   # P0_pre/model.pt
STEPS, BATCH, MAX_LEN, WORKERS = 27658, 32, 600, 2
RUNSET = "h1"                               # "h1" (Addendum 66), "h2" (69), "h4" (74), "h5" (76) or "h6" (79)
# (arm, held out, persons of the new pack or None = every person not held out)
H1_RUNS = [("front", "HFAD3", None), ("all4", "HFAD3", None), ("front", "ALL", None), ("all4", "ALL", None)]
H1_REHEARSAL = [("front", "HFAD3", None), ("all4", "HFAD3", None), ("all4", "ALL", None)]
H2_RUNS = [("front", "HFAD3", ("person101", "person151", "person203", "person253")),
           ("front", "HFAD3", ("person101",)),
           ("front", "HFAD3", ("person101", "person151")),
           ("front", "HFAD3", ("person101", "person151", "person203")),
           ("front", "HFAD3", ("person203",)),
           ("front", "HFAD3", ("person203", "person253")),
           ("front", "HFAD3", ("person151", "person203", "person253")),
           ("all4", "HFAD3", ("person101",))]
H2_REHEARSAL = [("front", "HFAD3", ("person101",)), ("all4", "HFAD3", ("person101",)),
                ("front", "HFAD3", ("person101", "person151", "person203", "person253"))]
H4_RUNS = ["B", "MIX", "G1", "G2", "G3", "S100", "S200", "S300"]       # variants of h4_data.VARIANTS
H4_REHEARSAL = ["G1", "MIX", "S100"]
H5_RUNS = ["MIX", "MIX100"]                 # Addendum 76: everybody trained, MIX's clip draw, model saved
H5_REHEARSAL = ["MIX", "MIX100"]
H6_RUNS = ["MIX"]                           # Addendum 79: part 4's MIX run (HFAD3 held out) again, model saved
H6_REHEARSAL = ["MIX"]
REHEARSAL_STEPS, REHEARSAL_BATCH, REHEARSAL_TEST_CLIPS = 20, 8, 40
H_FILES = ["rumooz_ml/psl_sent/h_data.py", "scripts/psl_sent/h_train_run.py"]
H4_FILES = ["rumooz_ml/psl_sent/l_data.py", "rumooz_ml/psl_sent/h4_data.py", "scripts/psl_sent/h4_train_run.py"]
H5_FILES = ["scripts/psl_sent/h5_train_run.py"]
H6_FILES = ["scripts/psl_sent/h6_train_run.py"]
PACK_PROCS = 4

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


def by_sha(want, prefer):
    for pat in ("*.pt", "*.bin"):
        for p in find_all(pat, prefer):
            if os.path.getsize(p) > 1_000_000 and sha256(p) == want:
                return p
    return None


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
    return man


say(f"STAGE {STAGE}; python {sys.version.split()[0]}; cpus {os.cpu_count()}")
if STAGE not in ("pack", "rehearsal", "train"):
    stop(f"unknown STAGE {STAGE!r}")
if RUNSET not in ("h1", "h2", "h4", "h5", "h6"):
    stop(f"unknown RUNSET {RUNSET!r}")
hc = find_all(H_CODE_GLOB, H_DATASET)
if len(hc) != 1:
    stop(f"expected one stage-H code archive, found {hc}")
code_h = os.path.join(W, "code_h")
h_man = unpack(hc[0], H_MANIFEST, code_h)
b_points = one(B_PACK, B_DATASET)
if not b_points or sha256(b_points) != B_PACK_SHA256:
    stop(f"the stage-B pack is missing or not the expected file: {b_points}")

# ------------------------------------------------------------------ pack
if STAGE == "pack":
    out = os.path.join(W, "psl_sent_h")
    os.makedirs(out, exist_ok=True)
    rc = subprocess.call([py, "-I", "-u", os.path.join(code_h, "scripts", "psl_sent", "h_fetch_pack.py"),
                          "--out", out, "--b-pack", b_points, "--work", "/tmp/h_zips", "--procs", str(PACK_PROCS)],
                         cwd=code_h)
    shutil.rmtree("/tmp/h_zips", ignore_errors=True)
    shutil.rmtree(os.path.join(out, "zips"), ignore_errors=True)
    if rc == 0:
        shutil.rmtree(os.path.join(out, "parts"), ignore_errors=True)       # the pack holds the same clips
    say(f"pack rc={rc} after {(time.time() - T0) / 60:.1f} min; files: "
        f"{[(f, os.path.getsize(os.path.join(out, f))) for f in sorted(os.listdir(out)) if os.path.isfile(os.path.join(out, f))]}")
    shutil.rmtree(code_h, ignore_errors=True)
    sys.exit(rc)

# ------------------------------------------------------------------ train / rehearsal
import torch  # noqa: E402

REH = STAGE == "rehearsal"
say(f"torch {torch.__version__}, cuda {torch.cuda.is_available()}, gpus {torch.cuda.device_count()}")
if not REH and torch.cuda.device_count() < 1:
    stop("NO GPU in this session")
slots = ["cpu"] if REH else [f"cuda:{i}" for i in range(torch.cuda.device_count())]

h_pack = one(H_PACK)
xz = find_all(X_CODE_GLOB, X_DATASET)
k_points, extra = one(K_PACK, K_DATASET), one(E_PACK, B_DATASET)
d_model, p0_model = by_sha(D_MODEL_SHA256, B_DATASET), by_sha(P0_MODEL_SHA256, X_DATASET)
say(f"inputs: new pack {h_pack}; stage-X code {xz}; stage-B pack {b_points}; extra pack {extra}; PakSign pack "
    f"{k_points}; D1 model {d_model}; P0_pre model {p0_model}")
if not (h_pack and len(xz) == 1 and k_points and extra and d_model and p0_model):
    stop("an input is missing (see the line above)")
if sha256(extra) != E_PACK_SHA256:
    stop(f"{extra} is not the expected file (SHA-256)")
sha_file = h_pack + ".sha256"
h_sha = sha256(h_pack)
if not os.path.isfile(sha_file) or open(sha_file).read().split()[0] != h_sha:
    stop(f"{h_pack}: SHA-256 {h_sha} does not match its .sha256 file")
say(f"new pack sha256 {h_sha}, {os.path.getsize(h_pack)} bytes")
code_x = os.path.join(W, "code_x")
unpack(xz[0], X_MANIFEST, code_x)
if RUNSET in ("h4", "h5", "h6"):
    H_FILES = H_FILES + H4_FILES + {"h5": H5_FILES, "h6": H6_FILES}.get(RUNSET, [])
for rel in H_FILES:                          # the only files added to the frozen stage-X code
    src, dst = os.path.join(code_h, rel), os.path.join(code_x, rel)
    if os.path.exists(dst):
        stop(f"{rel} already exists in the stage-X archive")
    shutil.copyfile(src, dst)
    if sha256(dst) != h_man["files"][rel]:
        stop(f"{rel}: the copy differs from the stage-H manifest")
say(f"stage-H files copied into the stage-X code: {H_FILES}")
tag = "h" if RUNSET == "h1" else RUNSET
out = os.path.join(W, f"psl_sent_{tag}_rehearsal" if REH else f"psl_sent_{tag}_runs")
os.makedirs(os.path.join(out, "logs"), exist_ok=True)
steps = REHEARSAL_STEPS if REH else STEPS
batch = REHEARSAL_BATCH if REH else BATCH


def run_name(arm, held, people):
    if people:
        return f"H2_{arm}_p{'-'.join(p[len('person'):] for p in sorted(people))}_{held}_{steps}"
    return f"H1_{arm}_{held}_{steps}"


def h_cmd(arm, held, people, device, variant=None, part="h4"):
    cfg = os.path.join(code_x, "configs", "psl_sent")
    name = f"{part.upper()}_{variant}_{arm}_{held}_{steps}" if variant else run_name(arm, held, people)
    script = f"{part}_train_run.py" if variant else "h_train_run.py"
    cmd = [py, "-I", "-u", os.path.join(code_x, "scripts", "psl_sent", script)] + (
        [f"--{part}-variant", variant] if variant else []) + ["--h-pack", h_pack,
           "--h-arm", arm] + (["--h-people", ",".join(people)] if people else []) + [
           "--part", "x1", "--arm", "p0", "--held-out", held,
           "--steps", str(steps), "--name", name, "--batch", str(batch), "--max-len", str(MAX_LEN), "--device", device,
           "--workers", str(WORKERS), "--points", b_points, "--extra", extra, "--k-points", k_points,
           "--k-splits", os.path.join(cfg, "k_splits.json"), "--vocab", os.path.join(cfg, "b_vocab.json"),
           "--d-vocab", os.path.join(cfg, "d_vocab.json"), "--words", os.path.join(cfg, "d_words.csv"),
           "--signers", os.path.join(cfg, "d_signers.json"), "--folds-dir", os.path.join(cfg, "b_folds"),
           "--halves-config", os.path.join(cfg, "x_halves.json"), "--p0-model", p0_model, "--d-model", d_model,
           "--log-every", "1" if REH else "50", "--out", os.path.join(out, name)]
    if held == "ALL" and not variant:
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


if RUNSET == "h4":
    jobs = [(f"H4_{v}_front_HFAD3_{steps}", (lambda dev, v=v: h_cmd("front", "HFAD3", None, dev, v)))
            for v in (H4_REHEARSAL if REH else H4_RUNS)]
elif RUNSET == "h5":                        # h5_train_run.py adds --save-model itself
    jobs = [(f"H5_{v}_front_ALL_{steps}", (lambda dev, v=v: h_cmd("front", "ALL", None, dev, v, "h5")))
            for v in (H5_REHEARSAL if REH else H5_RUNS)]
elif RUNSET == "h6":                        # h6_train_run.py adds --save-model itself
    jobs = [(f"H6_{v}_front_HFAD3_{steps}", (lambda dev, v=v: h_cmd("front", "HFAD3", None, dev, v, "h6")))
            for v in (H6_REHEARSAL if REH else H6_RUNS)]
else:
    runs = {("h1", True): H1_REHEARSAL, ("h1", False): H1_RUNS, ("h2", True): H2_REHEARSAL,
            ("h2", False): H2_RUNS}[(RUNSET, REH)]
    jobs = [(run_name(arm, held, ppl), (lambda dev, arm=arm, held=held, ppl=ppl: h_cmd(arm, held, ppl, dev)))
            for arm, held, ppl in runs]
rcs = run_queue(jobs)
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
    hj = os.path.join(out, name, "h_run.json")
    if os.path.isfile(hj):
        h = json.load(open(hj))
        say(f"{name}: added clips {h.get('h_clips_loaded')} by person {h.get('h_clips_by_person')}, by camera "
            f"{h.get('h_clips_by_camera')}; words that gained people {h.get('words_that_gained_people')}")
    h4j = os.path.join(out, name, f"{RUNSET}_run.json" if RUNSET in ("h5", "h6") else "h4_run.json")
    if os.path.isfile(h4j):
        h = json.load(open(h4j))
        say(f"{name}: variant {h.get('variant')}, group {h.get('pipeline', {}).get('group')}, clip share "
            f"{h.get('clip_share')}, seed {h.get('seed')}, score lists {h.get('score_clips_by_test')}, scores.npz "
            f"{os.path.getsize(os.path.join(out, name, 'scores.npz'))} bytes")
saved = sorted(glob.glob(os.path.join(out, "*", "model.pt")))
say(f"model files: {[(os.path.basename(os.path.dirname(m)), os.path.getsize(m)) for m in saved]}")
if REH:
    for m in saved:
        os.remove(m)
say(f"all done: {rcs}; {(time.time() - T0) / 3600:.2f} h")
shutil.rmtree(code_h, ignore_errors=True)
shutil.rmtree(code_x, ignore_errors=True)
sys.exit(0 if rcs and all(v == 0 for v in rcs.values()) else 3)
