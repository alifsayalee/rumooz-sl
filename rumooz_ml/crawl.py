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
  page plays); the others are listed in `extra_video_urls`. With
  `all_variants=True` (off by default) they are downloaded too, as
  `<wordId>-<slug>__v2.mp4`, `__v3`, ...
- If the `videos` JSON is missing (page layout changed), the crawler logs a
  loud WARNING, leaves `n_videos` empty (unknown, not 0) and sets `warning`.

Classes are keyed by `word_id` (column `class_key`), never by the English
label: 33-38 English labels appear on more than one page (e.g. "fly" x3:
insect, verb, cloth). Identical videos (same sha256) on different pages are
marked with `duplicate_of` = the word_id of the first page that has it;
`label_n_pages` counts pages sharing the (lower-cased) English label.

Politeness: one page at a time, `delay` seconds between pages (default 1.5),
custom User-Agent, pages cached under data/raw/_page_cache, downloads
retried with exponential backoff (429 / 5xx / network errors). Resumable:
a page whose index row is complete (video URL known and, when downloading,
the local file matches the recorded sha256) is skipped BEFORE its page is
fetched. `refresh=True` re-fetches such pages anyway (bypassing the page
cache) and re-downloads the video if its `video_url` changed.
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
    "class_key", "duplicate_of", "label_n_pages", "variant_local_paths", "variant_sha256s", "warning",
]
RETRY_STATUS = {429, 500, 502, 503, 504}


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
    n_videos: int | None = None  # None = the page's `videos` JSON was not found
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


def parse_page_json(html: str, wp: WordPage) -> bool:
    """Fill gloss / Urdu / roman / category / video list from the embedded JSON blob.

    Returns False if the `videos` JSON was not found or did not parse (wp.n_videos stays None).
    """
    text = _unescape_rsc(html)
    found = False
    m = re.search(r'"videos":(\[.*?\]),"concept":', text, flags=re.S)
    if m:
        try:
            vids = json.loads(m.group(1))
            found = True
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
    return found


def fetch_html_info(url: str, session=None, cache_dir: Path | None = None, use_cache: bool = True,
                    retries: int = 3, backoff: float = 2.0, sleep=time.sleep) -> WordPage:
    """No-browser fallback: GET the HTML and parse the <source> tag + JSON blob."""
    import requests

    wp = parse_word_url(url)
    html = None
    cache = cache_dir / f"{wp.category_id}-{wp.category_slug}__{wp.word_id}-{wp.slug}.html" if cache_dir else None
    if use_cache and cache and cache.exists():
        html = cache.read_text(encoding="utf-8")
    if html is None:
        s = session or requests.Session()

        def get():
            r = s.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
            r.raise_for_status()
            return r.text

        html = with_retries(get, retries, backoff, sleep)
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


def _retryable(exc: Exception) -> bool:
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) is not None:
        return resp.status_code in RETRY_STATUS
    try:
        import requests
        return isinstance(exc, (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError))
    except ImportError:  # pragma: no cover
        return isinstance(exc, (ConnectionError, TimeoutError))


def with_retries(fn, retries: int = 4, backoff: float = 2.0, sleep=time.sleep, log=print):
    """Call fn(); on a retryable error (network, 429, 5xx) wait backoff * 2**k seconds and retry."""
    for k in range(retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            if k == retries or not _retryable(exc):
                raise
            wait_s = backoff * (2 ** k)
            log(f"  retry {k + 1}/{retries} in {wait_s:.0f}s after {exc!r}")
            sleep(wait_s)


def download(url: str, dest: Path, session=None, retries: int = 4, backoff: float = 2.0,
             sleep=time.sleep, log=print) -> tuple[str, int]:
    """Stream to a .part file, then rename; retried with backoff. Returns (sha256, bytes)."""
    import requests

    s = session or requests.Session()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    def once():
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

    return with_retries(once, retries, backoff, sleep, log)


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


def _order(r: dict) -> tuple[int, int]:
    return int(r["category_id"]), int(r["word_id"])


def finalize_index(rows: dict[str, dict]) -> dict[str, dict]:
    """Set class_key (= word_id), duplicate_of (same sha256 as an earlier page) and label_n_pages.

    "Earlier" = index order (category_id, word_id), so the result does not depend on crawl order.
    Rows with `duplicate_of` set are the same video as another class: drop them before training.
    """
    ordered = sorted(rows.values(), key=_order)
    first_by_sha: dict[str, str] = {}
    label_count: dict[str, int] = {}
    for r in ordered:
        r["class_key"] = str(r["word_id"])
        sha = r.get("sha256") or ""
        if sha and sha in first_by_sha and first_by_sha[sha] != str(r["word_id"]):
            r["duplicate_of"] = first_by_sha[sha]
        else:
            r["duplicate_of"] = ""
            if sha:
                first_by_sha[sha] = str(r["word_id"])
        lab = (r.get("gloss") or "").strip().lower()
        if lab:
            label_count[lab] = label_count.get(lab, 0) + 1
    for r in ordered:
        lab = (r.get("gloss") or "").strip().lower()
        r["label_n_pages"] = label_count.get(lab, "") if lab else ""
    return rows


def write_index(path: Path, rows: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    finalize_index(rows)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows.values(), key=_order):
            w.writerow(r)
    tmp.replace(path)


def variant_path(main: Path, k: int) -> Path:
    """<wordId>-<slug>__v<k>.mp4 next to the main video (k = 2, 3, ...)."""
    return main.with_name(f"{main.stem}__v{k}{main.suffix}")


def is_finished(row: dict | None, data_root: Path, download_videos: bool, all_variants: bool = False) -> bool:
    """Can this page be skipped without fetching it? (video URL known; local files match their sha256)."""
    if not row or not row.get("video_url"):
        return False
    if not download_videos:
        return True
    lp, sha = row.get("local_path"), row.get("sha256")
    if not lp or not sha or not (data_root / lp).exists() or sha256_file(data_root / lp) != sha:
        return False
    if all_variants:
        extra = (row.get("extra_video_urls") or "").split()
        paths = (row.get("variant_local_paths") or "").split()
        shas = (row.get("variant_sha256s") or "").split()
        if len(paths) != len(extra) or len(shas) != len(extra):
            return False
        return all((data_root / p).exists() and sha256_file(data_root / p) == h for p, h in zip(paths, shas))
    return True


def crawl(urls: list[str], data_root: Path, index_path: Path, delay: float = 1.5,
          download_videos: bool = True, use_browser: bool = True, log=print, refresh: bool = False,
          all_variants: bool = False, retries: int = 4, backoff: float = 2.0, sleep=time.sleep,
          fetcher=None, session=None) -> dict[str, dict]:
    """Visit each word page (one at a time), record it in the index, optionally download the MP4(s).

    Pages whose row is already complete are skipped BEFORE fetching, unless `refresh`.
    `all_variants` also downloads the page's other videos (`__v2`, `__v3`, ...).
    `fetcher(url) -> WordPage` and `session` can be injected (tests); by default Playwright or
    plain HTML fetching is used, as chosen by `use_browser`.
    """
    import requests

    raw_root = data_root / "raw" / "psl_dictionary"
    cache_dir = data_root / "raw" / "_page_cache"
    rows = read_index(index_path)
    session = session or requests.Session()
    stats = {"skipped": 0, "fetched": 0, "errors": 0, "warnings": 0, "downloads": 0}

    def get(url, dest):
        sha, nbytes = download(url, dest, session, retries=retries, backoff=backoff, sleep=sleep, log=log)
        stats["downloads"] += 1
        log(f"  downloaded {nbytes/1e6:.2f} MB -> {dest}")
        sleep(delay)
        return sha, nbytes

    def handle(wp: WordPage):
        dest = local_video_path(raw_root, wp)
        old = rows.get(wp.page_url, {})
        row = {**old, **{k: v for k, v in asdict(wp).items() if k in INDEX_FIELDS}}
        row["n_videos"] = "" if wp.n_videos is None else wp.n_videos
        row["extra_video_urls"] = " ".join(wp.extra_video_urls)
        row["crawled_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        warnings = []
        if wp.n_videos is None:
            warnings.append("no_videos_json")
            log(f"  !!!!! WARNING: no `videos` JSON found on {wp.page_url}: n_videos unknown, Urdu/roman "
                f"labels and sign variants may be missing (page layout changed?) !!!!!")
        if not wp.video_url:
            warnings.append("no_video_url")
            log(f"  !!!!! WARNING: no video URL found on {wp.page_url} !!!!!")
        stats["warnings"] += len(warnings)
        row["warning"] = " ".join(warnings)
        if download_videos and wp.video_url:
            url_changed = bool(old.get("video_url")) and old["video_url"] != wp.video_url
            if url_changed:
                log(f"  video_url changed ({old['video_url']} -> {wp.video_url}): re-downloading")
            if not url_changed and dest.exists() and old.get("sha256") and old["sha256"] == sha256_file(dest):
                log(f"  exists, sha256 matches: {dest}")
            else:
                row["sha256"], row["bytes"] = get(wp.video_url, dest)
            row["local_path"] = dest.relative_to(data_root).as_posix()
            row.update(probe_video(dest))
            if all_variants:
                old_shas = (old.get("variant_sha256s") or "").split()
                old_urls = (old.get("extra_video_urls") or "").split()
                paths, shas = [], []
                for i, vurl in enumerate(wp.extra_video_urls):
                    vdest = variant_path(dest, i + 2)
                    unchanged = (i < len(old_urls) and old_urls[i] == vurl and i < len(old_shas)
                                 and vdest.exists() and sha256_file(vdest) == old_shas[i])
                    vsha = old_shas[i] if unchanged else get(vurl, vdest)[0]
                    if vsha == row.get("sha256"):
                        log(f"  variant {i + 2} is byte-identical to the main video")
                    paths.append(vdest.relative_to(data_root).as_posix())
                    shas.append(vsha)
                row["variant_local_paths"], row["variant_sha256s"] = " ".join(paths), " ".join(shas)
        rows[wp.page_url] = row
        write_index(index_path, rows)  # after every page: resumable

    def run(fetch):
        for i, url in enumerate(urls):
            if not refresh and is_finished(rows.get(url), data_root, download_videos, all_variants):
                stats["skipped"] += 1
                continue
            log(f"[{i+1}/{len(urls)}] {url}")
            try:
                wp = fetch(url)
                stats["fetched"] += 1
                handle(wp)
            except Exception as exc:  # keep going, report
                stats["errors"] += 1
                log(f"  ERROR {exc!r}")
            sleep(delay)

    if fetcher is not None:
        run(fetcher)
    elif use_browser:
        with BrowserCrawler(cache_dir=cache_dir) as bc:
            run(bc.fetch)
    else:
        run(lambda u: fetch_html_info(u, session, cache_dir, use_cache=not refresh, retries=retries,
                                      backoff=backoff, sleep=sleep))
    log(f"crawl: {stats['fetched']} fetched, {stats['skipped']} skipped (already complete), "
        f"{stats['downloads']} downloads, {stats['errors']} errors, {stats['warnings']} WARNINGS")
    return rows


def label_collisions(rows: dict[str, dict]) -> dict[str, list[str]]:
    """English labels (lower-cased) used by more than one word page -> their word_ids."""
    by_label: dict[str, list[str]] = {}
    for r in sorted(rows.values(), key=_order):
        lab = (r.get("gloss") or "").strip().lower()
        if lab:
            by_label.setdefault(lab, []).append(str(r["word_id"]))
    return {k: v for k, v in by_label.items() if len(v) > 1}
