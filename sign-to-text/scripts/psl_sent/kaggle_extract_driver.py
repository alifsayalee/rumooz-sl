"""rumooz-psl-extract: run the team's common extractor on Kaggle's CPU machines (no GPU, internet on).

MODE "dict":  for each psl.org.pk dictionary category in GROUP: download its videos with the team's scraper
              (used with FESF's permission; one request every 1.5 s), extract the points with 4 processes,
              DELETE the videos, zip the points of the category. Stops cleanly before the time limit, so every
              finished category is saved.
MODE "cslr":  extract every video of the attached open data set CSLRPSL2024 (research use only) and zip the points.
MODE "smoke": a tiny check of both paths (one small category with 3 words; 4 CSLR videos).

Videos never leave Kaggle's temporary disk; only points (.npz) and the scraper's manifest are kept, in the
private output of a private kernel.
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

MODE = "smoke"                    # "smoke", "dict" or "cslr"
GROUP = ["82-education"]          # dictionary categories of this kernel (MODE "dict")
HARD_STOP_H = 10.0                # leave time to zip and save before Kaggle's 12-hour limit
NPROC = 4
MODEL_SHA = "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"

T0 = time.time()
DEADLINE = T0 + HARD_STOP_H * 3600
W = "/kaggle/working"
TMP = "/kaggle/tmp_rumooz"
OUT = os.path.join(W, "out")
os.environ["PYTHONUNBUFFERED"] = "1"
py = sys.executable


def say(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def find(pattern):
    hits = sorted(glob.glob("/kaggle/input/**/" + pattern, recursive=True))
    return hits[0] if hits else None


def left_h():
    return (DEADLINE - time.time()) / 3600


def finish(code=0):
    with open(os.path.join(OUT, "run_summary.json"), "w") as f:
        json.dump(SUMMARY, f, indent=1)
    shutil.rmtree(TMP, ignore_errors=True)
    shutil.rmtree(os.path.join(W, "code"), ignore_errors=True)
    say(f"finished after {(time.time() - T0) / 3600:.2f} h, exit {code}")
    sys.exit(code)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def extract(videos_dir, out_dir, limit=0):
    """4 processes over the folder; returns the number of valid .npz written."""
    procs = []
    for k in range(NPROC):
        cmd = [py, EXTRACT, "--videos", videos_dir, "--out", out_dir, "--model", MODEL, "--shard", f"{k}/{NPROC}",
               "--deadline", str(DEADLINE)]
        if limit:
            cmd += ["--limit", str(limit)]
        log = open(os.path.join(TMP, f"extract_{k}.log"), "w")
        procs.append((subprocess.Popen(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT), log))
    for p, log in procs:
        p.wait()
        log.close()
    for k in range(NPROC):
        lines = [x for x in open(os.path.join(TMP, f"extract_{k}.log"), errors="replace").read().splitlines()
                 if "ERROR" in x or "Traceback" in x or "deadline" in x or "Error" in x]
        for x in lines[:5]:
            say(f"  shard {k}: {x[:300]}")
    return len(glob.glob(os.path.join(out_dir, "**", "*.npz"), recursive=True))


def zip_dir(src, dst):
    n = 0
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        for root, _, files in os.walk(src):
            for fn in sorted(files):
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, os.path.dirname(src)))
                n += 1
    return n


os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)
SUMMARY = {"mode": MODE, "group": GROUP, "categories": {}, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
say(f"mode {MODE}; cpus {os.cpu_count()}; python {sys.version.split()[0]}")

# ---- code and model ----
CODE = os.path.join(W, "code")
z = find("psl_extract_code*.zip")
if z:
    zipfile.ZipFile(z).extractall(CODE)
else:
    hit = find("extract_tasks_plain.py")
    if hit is None:
        say("STOP: code not found under /kaggle/input")
        sys.exit(3)
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hit))), CODE)
EXTRACT = os.path.join(CODE, "scripts", "psl_sent", "extract_tasks_plain.py")
SCRAPER = os.path.join(CODE, "scraper", "psl_scraper.py")
MODEL = find("holistic_landmarker.task")
if not (os.path.isfile(EXTRACT) and os.path.isfile(SCRAPER) and MODEL):
    say(f"STOP: missing piece: extract {os.path.isfile(EXTRACT)} scraper {os.path.isfile(SCRAPER)} model {MODEL}")
    sys.exit(3)
if sha256(MODEL) != MODEL_SHA:
    say("STOP: the model file is not the frozen one")
    sys.exit(3)

# ---- the same library versions as on the laptop ----
rc = subprocess.call([py, "-m", "pip", "install", "-q", "mediapipe==1.2.3", "opencv-contrib-python==4.11.0.86"])
ver = subprocess.run([py, "-c", "import mediapipe, cv2, numpy; print(mediapipe.__version__, cv2.__version__, numpy.__version__)"],
                     capture_output=True, text=True)
say(f"pip rc {rc}; versions: {ver.stdout.strip()} {ver.stderr.strip()[-300:]}")
SUMMARY["versions"] = ver.stdout.strip()
if not ver.stdout.startswith("1.2.3 "):
    say("STOP: mediapipe 1.2.3 is not available here")
    finish(3)


def do_category(cat, limit_words=0):
    t = time.time()
    dl = os.path.join(TMP, "dl")
    cmd = [py, SCRAPER, "--categories", cat, "--out", dl, "--delay", "1.5"]
    if limit_words:
        cmd += ["--limit-words", str(limit_words)]
    with open(os.path.join(TMP, "scrape.log"), "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    vdir = os.path.join(dl, "videos", cat)
    n_vid = len(glob.glob(os.path.join(vdir, "*.mp4")))
    tail = open(os.path.join(TMP, "scrape.log"), errors="replace").read().splitlines()[-2:]
    say(f"{cat}: scraper rc {rc}, {n_vid} videos in {(time.time() - t) / 60:.1f} min; {' | '.join(x[:160] for x in tail)}")
    info = {"videos": n_vid, "scraper_rc": rc}
    if n_vid:
        pdir = os.path.join(TMP, "points", cat)
        n_npz = extract(vdir, pdir)
        n_files = zip_dir(pdir, os.path.join(OUT, f"psl_dict_points__{cat}.zip"))
        info.update({"npz": n_npz, "zip_entries": n_files, "complete": n_npz == n_vid})
        shutil.rmtree(pdir, ignore_errors=True)
        shutil.rmtree(vdir, ignore_errors=True)        # the videos are deleted here
    info["minutes"] = round((time.time() - t) / 60, 1)
    SUMMARY["categories"][cat] = info
    say(f"{cat}: {info}")
    for name in ("manifest.jsonl", "manifest.csv", "failed.txt", "missing_videos.txt", "progress.txt"):
        src = os.path.join(dl, name)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(OUT, f"scraper_{name}"))
    with open(os.path.join(OUT, "run_summary.json"), "w") as f:
        json.dump(SUMMARY, f, indent=1)
    return info


def do_cslr(limit=0):
    hit = find("*samples of sentences*")
    if hit is None:
        say("STOP: CSLRPSL2024 is not attached")
        return {"error": "not attached"}
    root = os.path.dirname(hit)
    n_vid = len(glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True))
    pdir = os.path.join(TMP, "points", "cslrpsl2024")
    n_npz = extract(root, pdir, limit=limit)
    n_files = zip_dir(pdir, os.path.join(OUT, "cslrpsl2024_points.zip"))
    for x in glob.glob(os.path.join(root, "*.xlsx")):
        shutil.copy(x, OUT)
    info = {"videos": n_vid, "npz": n_npz, "zip_entries": n_files, "complete": (n_npz == n_vid) and not limit}
    SUMMARY["cslr"] = info
    say(f"cslr: {info}")
    return info


if MODE == "smoke":
    a = do_category(GROUP[0], limit_words=3)
    b = do_cslr(limit=4)
    ok = a.get("npz", 0) >= 1 and b.get("npz", 0) >= 1
    say("SMOKE OK" if ok else "SMOKE FAILED")
    finish(0 if ok else 3)

if MODE == "dict":
    for cat in GROUP:
        if left_h() < 0.4:
            say(f"time limit close ({left_h():.2f} h left): stopping before {cat}")
            SUMMARY.setdefault("not_started", []).append(cat)
            continue
        try:
            do_category(cat)
        except Exception as exc:  # noqa: BLE001  keep the finished categories
            say(f"{cat}: ERROR {exc!r}")
            SUMMARY["categories"][cat] = {"error": repr(exc)}
    finish(0)

if MODE == "cslr":
    try:
        do_cslr()
    except Exception as exc:  # noqa: BLE001
        say(f"cslr: ERROR {exc!r}")
        SUMMARY["cslr"] = {"error": repr(exc)}
    finish(0)

say(f"STOP: unknown MODE {MODE!r}")
sys.exit(3)
