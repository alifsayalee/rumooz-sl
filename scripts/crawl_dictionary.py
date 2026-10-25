"""Crawl psl.org.pk dictionary word pages, download their MP4s, write the index CSV.

Run in .venv (needs playwright + chromium installed under D:\\rumooz\\.playwright):

    .venv\\Scripts\\python scripts\\crawl_dictionary.py --urls URL [URL ...]
    .venv\\Scripts\\python scripts\\crawl_dictionary.py --url-file urls.txt
    .venv\\Scripts\\python scripts\\crawl_dictionary.py --category https://psl.org.pk/dictionary/27-colors --limit 5
    .venv\\Scripts\\python scripts\\crawl_dictionary.py --urls ... --no-download   # index only

Output: data/manifests/psl_dictionary_index.csv (one row per word page) and
data/raw/psl_dictionary/<catId>-<category>/<wordId>-<slug>.mp4.
Polite: one page at a time, --delay seconds between requests (default 1.5).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rumooz_ml.crawl import BrowserCrawler, crawl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urls", nargs="*", default=[], help="word-page URLs")
    ap.add_argument("--url-file", help="text file, one word-page URL per line")
    ap.add_argument("--category", action="append", default=[], help="category page URL(s) to expand into word URLs")
    ap.add_argument("--limit", type=int, default=0, help="max words per category (pilot runs)")
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--index", default=None, help="default: <data-root>/manifests/psl_dictionary_index.csv")
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--no-browser", action="store_true", help="plain HTTP GET + HTML parsing instead of Playwright")
    a = ap.parse_args()

    urls = list(a.urls)
    if a.url_file:
        urls += [ln.strip() for ln in Path(a.url_file).read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.startswith("#")]
    if a.category:
        import time
        with BrowserCrawler() as bc:
            for c in a.category:
                found = bc.category_word_urls(c)
                print(f"{c}: {len(found)} word links")
                urls += found[: a.limit] if a.limit else found
                time.sleep(a.delay)
    urls = list(dict.fromkeys(urls))
    if not urls:
        ap.error("no URLs given")

    data_root = Path(a.data_root)
    index = Path(a.index) if a.index else data_root / "manifests" / "psl_dictionary_index.csv"
    rows = crawl(urls, data_root, index, delay=a.delay, download_videos=not a.no_download,
                 use_browser=not a.no_browser)
    ok = [r for r in rows.values() if r.get("page_url") in urls and r.get("video_url")]
    print(f"done: {len(ok)}/{len(urls)} pages with a video URL; index -> {index}")


if __name__ == "__main__":
    main()
