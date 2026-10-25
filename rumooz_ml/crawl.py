"""Polite crawler for psl.org.pk dictionary word pages.

How the site exposes videos (checked 25 Oct 2026):
- Word pages: https://psl.org.pk/dictionary/<catId>-<category>/<wordId>-<slug>
- The page is Next.js. The <video> element's <source> points to an MP4 on
  d2a517kx38mlos.cloudfront.net (`.../psl/public/videos/p/720p/<name>.mp4`).
- The server-rendered HTML ALSO carries the data as a React-Server-Components
  JSON blob (`"videos":[{... "video_url": ..., "title_secondary": <Urdu>, ...}]`),
  so a plain HTTP GET works too. We use Playwright (headless Chromium) as the
  primary method because it reads exactly what a browser plays
  (`video.currentSrc`), and parse the JSON blob for extra fields (Urdu label,
  roman Urdu, number of videos per concept). `fetch_html_info` is the
  no-browser fallback and is used to cross-check.
- A concept can have more than one video (the `videos` array, e.g. sign
  variants). We record `n_videos` and download the first one (the one the
  page plays); the others are listed in `extra_video_urls`.

Politeness: one page at a time, `delay` seconds between pages (default 1.5),
custom User-Agent, pages cached under data/raw/_page_cache, resumable
(existing files with a matching sha256 in the manifest are skipped).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

USER_AGENT = ("RumoozFYP/0.1 (NUST SEECS BSCS final-year project, PSL research with FESF permission; "
              "contact: alifsayalee on GitHub)")
WORD_URL_RE = re.compile(r"^/dictionary/(?P<cat_id>\d+)-(?P<cat>[^/]+)/(?P<word_id>\d+)-(?P<slug>[^/?#]+)/?$")

INDEX_FIELDS = [
    "word_id", "gloss", "gloss_urdu", "gloss_roman", "category", "category_id", "category_slug",
    "page_url", "video_url", "n_videos", "extra_video_urls", "local_path", "sha256", "bytes",
    "duration_s", "fps", "n_frames", "width", "height", "method", "crawled_at",
]


@dataclass
class WordPage:
    page_url: str
    category_id: int
    category_slug: str
    word_id: int
    slug: str
    gloss: str = ""
    gloss_urdu: str = ""
    gloss_roman: str = ""
    category: str = ""
    video_url: str = ""
    n_videos: int = 0
    extra_video_urls: list[str] = field(default_factory=list)
    method: str = ""


def parse_word_url(url: str) -> WordPage:
    m = WORD_URL_RE.match(urlparse(url).path)
    if not m:
        raise ValueError(f"not a dictionary word page URL: {url}")
    return WordPage(page_url=url, category_id=int(m["cat_id"]), category_slug=m["cat"],
                    word_id=int(m["word_id"]), slug=m["slug"])


def local_video_path(raw_root: Path, wp: WordPage) -> Path:
    """data/raw/psl_dictionary/<catId>-<category>/<wordId>-<slug>.mp4 (spec)."""
    return raw_root / f"{wp.category_id}-{wp.category_slug}" / f"{wp.word_id}-{wp.slug}.mp4"


def _unescape_rsc(html: str) -> str:
    """The RSC payload sits inside JS strings: quotes are escaped as \\". Undo that."""
    return html.replace('\\"', '"').replace("\\\\", "\\")


def parse_page_json(html: str, wp: WordPage) -> None:
    """Fill gloss / Urdu / roman / category / video list from the embedded JSON blob."""
    text = _unescape_rsc(html)
    m = re.search(r'"videos":(\[.*?\]),"concept":', text, flags=re.S)
    if m:
        try:
            vids = json.loads(m.group(1))
            urls = [v.get("video_url") for v in vids if v.get("video_url")]
            wp.n_videos = len(urls)
            if urls and not wp.video_url:
                wp.video_url = urls[0]
            wp.extra_video_urls = [u for u in urls if u != wp.video_url]
            if vids:
                wp.gloss = wp.gloss or (vids[0].get("title") or "")
                wp.gloss_urdu = wp.gloss_urdu or (vids[0].get("title_secondary") or "")
                wp.gloss_roman = wp.gloss_roman or (vids[0].get("title_roman") or "")
        except json.JSONDecodeError:
            pass
    m = re.search(r'"category":\{"id":(\d+),"slug":"([^"]*)","title":"([^"]*)"', text)
    if m:
        wp.category = wp.category or m.group(3)


def fetch_html_info(url: str, session=None, cache_dir: Path | None = None) -> WordPage:
    """No-browser fallback: GET the HTML and parse the <source> tag + JSON blob."""
    import requests

    wp = parse_word_url(url)
    html = None
    cache = cache_dir / f"{wp.category_id}-{wp.category_slug}__{wp.word_id}-{wp.slug}.html" if cache_dir else None
    if cache and cache.exists():
        html = cache.read_text(encoding="utf-8")
    if html is None:
        s = session or requests.Session()
        r = s.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
        r.raise_for_status()
        html = r.text
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(html, encoding="utf-8")
    m = re.search(r'<video[^>]*>\s*<source src="([^"]+\.mp4)"', html)
    if m:
        wp.video_url = m.group(1)
    parse_page_json(html, wp)
    wp.method = "html"
    return wp


class BrowserCrawler:
    """Headless Chromium via Playwright; reads <video>.currentSrc after the page's JS ran."""

    def __init__(self, cache_dir: Path | None = None, headless: bool = True):
        self.cache_dir = cache_dir
        self.headless = headless

    def __enter__(self):
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(__file__).resolve().parents[1] / ".playwright"))
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=self.headless)
        self._ctx = self._browser.new_context(user_agent=USER_AGENT)
        self._page = self._ctx.new_page()
        return self

    def __exit__(self, *exc):
        self._ctx.close()
        self._browser.close()
        self._pw.stop()

    def fetch(self, url: str, timeout_ms: int = 30000) -> WordPage:
        wp = parse_word_url(url)
        page = self._page
        page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
        page.wait_for_selector("video", timeout=timeout_ms)
        # currentSrc is only set once the media element picked a source; wait for it.
        page.wait_for_function("() => { const v = document.querySelector('video'); return v && v.currentSrc; }",
                               timeout=timeout_ms)
        info = page.evaluate("""() => {
            const v = document.querySelector('video');
            const box = v.closest('div.overflow-hidden') || v.parentElement;
            const h3 = box ? Array.from(box.querySelectorAll('h3')).map(e => e.textContent.trim()) : [];
            return {src: v.currentSrc, h3: h3, title: document.title};
        }""")
        wp.video_url = info["src"]
        h3 = info.get("h3") or []
        urdu = [t for t in h3 if re.search(r"[؀-ۿ]", t)]
        latin = [t for t in h3 if not re.search(r"[؀-ۿ]", t)]
        wp.gloss = latin[0] if latin else ""
        wp.gloss_urdu = urdu[0] if urdu else ""
        title = info.get("title") or ""
        if "|" in title:
            wp.category = title.split("|")[-1].strip()
        html = page.content()
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{wp.category_id}-{wp.category_slug}__{wp.word_id}-{wp.slug}.html").write_text(
                html, encoding="utf-8")
        parse_page_json(html, wp)
        wp.method = "playwright"
        return wp

    def category_word_urls(self, category_url: str, timeout_ms: int = 30000) -> list[str]:
        """All word-page links on a category page (absolute URLs, de-duplicated, page order)."""
        self._page.goto(category_url, wait_until="networkidle", timeout=timeout_ms)
        hrefs = self._page.eval_on_selector_all("a[href*='/dictionary/']", "els => els.map(e => e.getAttribute('href'))")
        out: list[str] = []
        for h in hrefs:
            path = urlparse(h).path
            if WORD_URL_RE.match(path):
                u = "https://psl.org.pk" + path
                if u not in out:
                    out.append(u)
        return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, session=None) -> tuple[str, int]:
    """Stream to a .part file, then rename. Returns (sha256, bytes)."""
    import requests

    s = session or requests.Session()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    n = 0
    with s.get(url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
                h.update(chunk)
                n += len(chunk)
    tmp.replace(dest)
    return h.hexdigest(), n


def probe_video(path: Path) -> dict:
    """fps / frame count / duration / size via OpenCV (if installed)."""
    try:
        import cv2
    except ImportError:
        return {}
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    hgt = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {"fps": round(fps, 3), "n_frames": n, "width": w, "height": hgt,
            "duration_s": round(n / fps, 3) if fps else ""}


def read_index(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["page_url"]: r for r in csv.DictReader(f)}


def write_index(path: Path, rows: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: (int(r["category_id"]), int(r["word_id"]))):
            w.writerow(r)
    tmp.replace(path)


def crawl(urls: list[str], data_root: Path, index_path: Path, delay: float = 1.5,
          download_videos: bool = True, use_browser: bool = True, log=print) -> dict[str, dict]:
    """Visit each word page (one at a time), record it in the index, optionally download the MP4."""
    import requests

    raw_root = data_root / "raw" / "psl_dictionary"
    cache_dir = data_root / "raw" / "_page_cache"
    rows = read_index(index_path)
    session = requests.Session()

    def handle(wp: WordPage):
        dest = local_video_path(raw_root, wp)
        row = {**rows.get(wp.page_url, {}), **{k: v for k, v in asdict(wp).items() if k in INDEX_FIELDS}}
        row["extra_video_urls"] = " ".join(wp.extra_video_urls)
        row["crawled_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        if download_videos and wp.video_url:
            old = rows.get(wp.page_url, {})
            if dest.exists() and old.get("sha256") and old["sha256"] == sha256_file(dest):
                log(f"  exists, sha256 matches: {dest}")
            else:
                sha, nbytes = download(wp.video_url, dest, session)
                row["sha256"], row["bytes"] = sha, nbytes
                log(f"  downloaded {nbytes/1e6:.2f} MB -> {dest}")
                time.sleep(delay)
            row["local_path"] = dest.relative_to(data_root).as_posix()
            row.update(probe_video(dest))
        rows[wp.page_url] = row
        write_index(index_path, rows)  # after every page: resumable

    if use_browser:
        with BrowserCrawler(cache_dir=cache_dir) as bc:
            for i, url in enumerate(urls):
                log(f"[{i+1}/{len(urls)}] {url}")
                try:
                    handle(bc.fetch(url))
                except Exception as exc:  # keep going, report
                    log(f"  ERROR {exc!r}")
                time.sleep(delay)
    else:
        for i, url in enumerate(urls):
            log(f"[{i+1}/{len(urls)}] {url}")
            try:
                handle(fetch_html_info(url, session, cache_dir))
            except Exception as exc:
                log(f"  ERROR {exc!r}")
            time.sleep(delay)
    return rows
