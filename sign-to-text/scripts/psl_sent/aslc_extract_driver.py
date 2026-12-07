"""rumooz-aslc-extract: the team's common extractor on ASL Citizen, on Kaggle's CPU machines (no GPU, internet on).

ASL Citizen (Microsoft Research licence: research use only, no sharing; used with Ali's OK of 7 Dec 2026) is ONE
42.8 GB zip on Microsoft's download server. This job never stores it: it reads the zip's directory and then the
videos of ITS part with HTTP range requests, a batch at a time, extracts the points with 4 processes (the same
extractor, model file and library versions as every clip of this project), keeps body + hand points only
(75 points, x and y, float16; pose visibility; time stamps) and DELETES the videos of the batch.

Private kernel, private output. Output: one small .npz per batch, the three split files, use.txt, run_summary.json.
A cut session keeps every finished batch (Kaggle keeps written files); START_BATCH continues a part later.
"""
import csv
import glob
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

MODE = "smoke"                    # "smoke" (2 batches of 20 videos) or "full"
SHARD, NSHARD = 0, 5              # this kernel does part SHARD of NSHARD (contiguous in the zip)
START_BATCH = 0                   # continue a part: the first batch that is still missing
BATCH = 400                       # videos fetched, extracted and deleted together
HARD_STOP_H = 10.6                # no new batch after this; Kaggle's limit is 12 hours
NPROC = 4
MODEL_SHA = "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"
URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
ZIP_SIZE = 45924134223
N_VIDEOS = 83399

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


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class RangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests, with one read-ahead block."""

    def __init__(self, url, block=32 << 20, retries=8):
        self.url, self.block, self.retries = url, block, retries
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            if r.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise OSError("the server does not offer range requests")
        self.pos = 0
        self.buf_start, self.buf = 0, b""
        self.fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _get(self, a, b):
        last = None
        for k in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "python-urllib"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = r.read()
                if len(data) != b - a:
                    raise OSError(f"short read {len(data)} of {b - a}")
                self.fetched += len(data)
                return data
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(5 * (k + 1))
        raise OSError(f"range {a}-{b} failed: {last!r}")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        a = self.pos
        if not (self.buf_start <= a and a + n <= self.buf_start + len(self.buf)):
            b = min(self.size, a + max(n, self.block))
            self.buf_start, self.buf = a, self._get(a, b)
        off = a - self.buf_start
        self.pos += n
        return self.buf[off:off + n]

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def write_summary():
    SUMMARY["hours"] = round((time.time() - T0) / 3600, 2)
    with open(os.path.join(OUT, "run_summary.json"), "w") as f:
        json.dump(SUMMARY, f, indent=1)


def finish(code=0):
    write_summary()
    shutil.rmtree(TMP, ignore_errors=True)
    shutil.rmtree(os.path.join(W, "code"), ignore_errors=True)
    say(f"finished after {(time.time() - T0) / 3600:.2f} h, exit {code}")
    sys.exit(code)


def extract(videos_dir, out_dir):
    procs = []
    for k in range(NPROC):
        cmd = [py, EXTRACT, "--videos", videos_dir, "--out", out_dir, "--model", MODEL, "--shard", f"{k}/{NPROC}",
               "--deadline", str(DEADLINE + 0.9 * 3600)]
        log = open(os.path.join(TMP, f"extract_{k}.log"), "w")
        procs.append((subprocess.Popen(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT), log))
    for p, log in procs:
        p.wait()
        log.close()
    for k in range(NPROC):
        lines = [x for x in open(os.path.join(TMP, f"extract_{k}.log"), errors="replace").read().splitlines()
                 if "ERROR" in x or "Traceback" in x or "deadline" in x or "Error" in x]
        for x in lines[:3]:
            say(f"  process {k}: {x[:300]}")


os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)
SUMMARY = {"mode": MODE, "shard": SHARD, "nshard": NSHARD, "start_batch": START_BATCH, "batch": BATCH, "batches": {},
           "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
say(f"mode {MODE}; part {SHARD} of {NSHARD}; cpus {os.cpu_count()}; python {sys.version.split()[0]}")
du = shutil.disk_usage("/kaggle")
say(f"disk /kaggle: {du.free / 1e9:.0f} GB free of {du.total / 1e9:.0f}; /kaggle/working: "
    f"{shutil.disk_usage(W).free / 1e9:.0f} GB free")

# ---- code and model (the extract kit data set) ----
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
MODEL = find("holistic_landmarker.task")
if not (os.path.isfile(EXTRACT) and MODEL):
    say(f"STOP: missing piece: extract {os.path.isfile(EXTRACT)} model {MODEL}")
    sys.exit(3)
if sha256(MODEL) != MODEL_SHA:
    say("STOP: the model file is not the frozen one")
    sys.exit(3)
rc = subprocess.call([py, "-m", "pip", "install", "-q", "mediapipe==1.2.3", "opencv-contrib-python==4.11.0.86"])
ver = subprocess.run([py, "-c", "import mediapipe, cv2, numpy; print(mediapipe.__version__, cv2.__version__, numpy.__version__)"],
                     capture_output=True, text=True)
say(f"pip rc {rc}; versions: {ver.stdout.strip()} {ver.stderr.strip()[-300:]}")
SUMMARY["versions"] = ver.stdout.strip()
if not ver.stdout.startswith("1.2.3 "):
    say("STOP: mediapipe 1.2.3 is not available here")
    finish(3)

import numpy as np  # noqa: E402

# ---- the zip's directory ----
rf = RangeFile(URL)
if rf.size != ZIP_SIZE:
    say(f"STOP: the file on the server has {rf.size} bytes, not {ZIP_SIZE}")
    finish(3)
zf = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=4 << 20))
infos = sorted((i for i in zf.infolist() if i.filename.lower().endswith(".mp4")), key=lambda i: i.header_offset)
say(f"zip directory read: {len(infos)} videos, {sum(i.file_size for i in infos) / 1e9:.1f} GB; {rf.fetched / 1e6:.0f} MB fetched")
if len(infos) != N_VIDEOS:
    say(f"STOP: {len(infos)} videos in the zip, not {N_VIDEOS}")
    finish(3)
for i in zf.infolist():
    if i.filename.lower().endswith((".csv", ".txt")):
        with open(os.path.join(OUT, os.path.basename(i.filename)), "wb") as f:
            f.write(zf.read(i))
mine = infos[SHARD * len(infos) // NSHARD:(SHARD + 1) * len(infos) // NSHARD]
size = 20 if MODE == "smoke" else BATCH
batches = [mine[k:k + size] for k in range(0, len(mine), size)]
if MODE == "smoke":
    batches = batches[:2]
SUMMARY.update({"videos_in_part": len(mine), "batches_in_part": len(batches),
                "first": mine[0].filename, "last": mine[-1].filename})
say(f"this part: {len(mine)} videos, {sum(i.file_size for i in mine) / 1e9:.1f} GB, {len(batches)} batches of {size}")

done_v = done_f = 0
t_work = time.time()
for j, part in enumerate(batches):
    if j < START_BATCH:
        continue
    if left_h() < 0:
        say(f"time limit close: stopping before batch {j}")
        SUMMARY.setdefault("not_started", []).append(j)
        continue
    t = time.time()
    vdir, pdir = os.path.join(TMP, "v"), os.path.join(TMP, "p")
    shutil.rmtree(vdir, ignore_errors=True)
    shutil.rmtree(pdir, ignore_errors=True)
    os.makedirs(vdir)
    try:
        for i in part:
            with zf.open(i) as src, open(os.path.join(vdir, os.path.basename(i.filename)), "wb") as dst:
                shutil.copyfileobj(src, dst, 4 << 20)
        t_dl = time.time() - t
        extract(vdir, pdir)
        xy, vis, tms, offs, names, fps, wd, ht, bad = [], [], [], [0], [], [], [], [], []
        rows = {}
        for rp in glob.glob(os.path.join(pdir, "_tasks_plain_report*.csv")):
            for r in csv.DictReader(open(rp, encoding="utf-8")):
                rows[r["video"]] = r
        for i in part:
            name = os.path.basename(i.filename)
            p = os.path.join(pdir, os.path.splitext(name)[0] + ".npz")
            r = rows.get(name, {})
            if not os.path.isfile(p) or r.get("status") != "ok":
                bad.append({"video": name, "status": r.get("status", "no output"), "error": r.get("error", "")[:200]})
                continue
            with np.load(p, allow_pickle=False) as d:
                lm = d["lm"]
                xy.append(np.asarray(lm[:, :75, :2], dtype=np.float16))
                vis.append(np.asarray(d["vis"], dtype=np.float16))
                tms.append(np.asarray(d["t_ms"], dtype=np.float64))
            offs.append(offs[-1] + len(lm))
            names.append(name)
            fps.append(float(r["fps"]))
            wd.append(int(r["width"]))
            ht.append(int(r["height"]))
        if names:
            np.savez_compressed(os.path.join(OUT, f"aslc_s{SHARD}of{NSHARD}_b{j:04d}.npz"),
                                xy=np.concatenate(xy), vis=np.concatenate(vis), t_ms=np.concatenate(tms),
                                offsets=np.array(offs, dtype=np.int64), name=np.array(names),
                                fps=np.array(fps), width=np.array(wd, dtype=np.int32), height=np.array(ht, dtype=np.int32))
        ms = [float(r["ms_per_frame"]) for r in rows.values() if r.get("ms_per_frame")]
        info = {"videos": len(part), "ok": len(names), "bad": bad[:20], "n_bad": len(bad), "frames": int(offs[-1]),
                "download_s": round(t_dl, 1), "minutes": round((time.time() - t) / 60, 2),
                "median_ms_per_frame": round(float(np.median(ms)), 1) if ms else None,
                "sizes": sorted({f"{a}x{b}" for a, b in zip(wd, ht)})[:6], "fps": sorted(set(fps))[:6]}
    except Exception as exc:  # noqa: BLE001  keep the finished batches
        info = {"videos": len(part), "error": repr(exc)[:300]}
    shutil.rmtree(vdir, ignore_errors=True)                       # the videos are deleted here
    shutil.rmtree(pdir, ignore_errors=True)
    SUMMARY["batches"][str(j)] = info
    done_v += info.get("ok", 0)
    done_f += info.get("frames", 0)
    el = time.time() - t_work
    todo = sum(len(b) for b in batches[j + 1:])
    say(f"batch {j} of {len(batches)}: {info} | so far {done_v} videos, {done_f} frames in {el / 60:.1f} min "
        f"({el / max(done_v, 1):.2f} s per video) -> the rest of this part needs about {todo * el / max(done_v, 1) / 3600:.1f} h; "
        f"{left_h():.1f} h left; output {sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)) / 1e6:.0f} MB")
    write_summary()

SUMMARY["videos_ok"] = done_v
SUMMARY["frames"] = done_f
SUMMARY["fetched_gb"] = round(rf.fetched / 1e9, 2)
if MODE == "smoke":
    ok = done_v >= 30
    say("SMOKE OK" if ok else "SMOKE FAILED")
    finish(0 if ok else 3)
finish(0)
