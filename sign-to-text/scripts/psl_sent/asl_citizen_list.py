"""List the files inside ASL_Citizen.zip on Microsoft's download server WITHOUT downloading it: only the zip's
directory (a few MB at the end of the file) is read with HTTP range requests.

    .venv\\Scripts\\python -I scripts\\psl_sent\\asl_citizen_list.py --out data/raw/asl_citizen/zip_members.json

ASL Citizen: Microsoft Research licence (research use only, no sharing); used with Ali's OK of 7 Dec 2026.
The same reader (RangeFile) lets a Kaggle job fetch single videos by range, so the 42.8 GB file is never stored.
"""
import argparse
import io
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
SIZE = 45924134223                       # Content-Length on 7 Dec 2026


class RangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests, with one read-ahead block."""

    def __init__(self, url: str, block: int = 8 << 20, retries: int = 5):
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

    def _get(self, a: int, b: int) -> bytes:
        last = None
        for k in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "python-urllib"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != b - a:
                    raise OSError(f"short read {len(data)} of {b - a}")
                self.fetched += len(data)
                return data
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(2 * (k + 1))
        raise OSError(f"range {a}-{b} failed: {last!r}")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        a = self.pos
        if not (self.buf_start <= a and a + n <= self.buf_start + len(self.buf)):
            want = max(n, self.block)
            b = min(self.size, a + want)
            self.buf_start, self.buf = a, self._get(a, b)
        off = a - self.buf_start
        self.pos += n
        return self.buf[off:off + n]

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    rf = RangeFile(URL, block=16 << 20)
    print("size", rf.size, "(expected", SIZE, ")")
    z = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20))
    infos = z.infolist()
    rows = [{"name": i.filename, "size": i.file_size, "packed": i.compress_size, "method": i.compress_type,
             "offset": i.header_offset} for i in infos]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"url": URL, "size": rf.size, "members": rows}), encoding="utf-8")
    ext = {}
    for r in rows:
        e = r["name"].rsplit(".", 1)[-1].lower() if "." in r["name"] and not r["name"].endswith("/") else "(folder)"
        c = ext.setdefault(e, [0, 0])
        c[0] += 1
        c[1] += r["size"]
    print(f"{len(rows)} members read in {time.time() - t0:.0f} s; {rf.fetched / 1e6:.1f} MB fetched")
    for e, (n, s) in sorted(ext.items(), key=lambda kv: -kv[1][1]):
        print(f"   .{e}: {n} files, {s / 1e9:.2f} GB")
    print("methods:", sorted({r["method"] for r in rows}), "| first names:", [r["name"] for r in rows[:6]])
    small = [r["name"] for r in rows if not r["name"].lower().endswith((".mp4", "/"))]
    print("files that are not videos:", small[:20])
    return 0


if __name__ == "__main__":
    sys.exit(main())
