"""Crawl psl.org.pk dictionary word pages, download their MP4s, write the index CSV.

Run in .venv (needs playwright + chromium installed under D:\\rumooz\\.playwright):

    .venv\\Scripts\\python scripts\\crawl_dictionary.py --urls URL [URL ...]
    .venv\\Scripts\\python scripts\\crawl_dictionary.py --url-file urls.txt
    .venv\\Scripts\\python scripts\\crawl_dictionary.py --category https://psl.org.pk/dictionary/27-colors --limit 5
    .venv\\Scripts\\python scripts\\crawl_dictionary.py --urls ... --no-download   # index only

Output: data/manifests/psl_dictionary_index.csv (one row per word page) and
data/raw/psl_dictionary/<catId>-<category>/<wordId>-<slug>.mp4.
Polite: one page at a time, --delay seconds between requests (default 1.5); downloads are
retried with exponential backoff. Resumable: pages already complete in the index (video URL
known, local file matches its sha256) are skipped without fetching; --refresh re-fetches them
and re-downloads any video whose URL changed. --all-variants (off by default) also downloads
every other video on a word page as <wordId>-<slug>__v2.mp4, __v3, ...
Classes are keyed by word_id (`class_key`); `duplicate_of` marks pages whose video is
byte-identical to an earlier page's (drop those before training).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rumooz_ml.crawl import BrowserCrawler, crawl, label_collisions  # noqa: E402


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
    ap.add_argument("--refresh", action="store_true",
                    help="re-fetch pages already complete in the index (re-download if video_url changed)")
    ap.add_argument("--all-variants", action="store_true",
                    help="also download every other video on a word page (<wordId>-<slug>__v2.mp4, ...); off by default")
    ap.add_argument("--retries", type=int, default=4, help="download retries (exponential backoff)")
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
                 use_browser=not a.no_browser, refresh=a.refresh, all_variants=a.all_variants, retries=a.retries)
    ok = [r for r in rows.values() if r.get("page_url") in urls and r.get("video_url")]
    dups = [r for r in rows.values() if r.get("duplicate_of")]
    warn = [r for r in rows.values() if r.get("warning")]
    coll = label_collisions(rows)
    print(f"done: {len(ok)}/{len(urls)} pages with a video URL; index -> {index}")
    print(f"index: {len(rows)} pages = classes (keyed by word_id); {len(dups)} duplicate videos (same sha256, "
          f"column duplicate_of); {len(coll)} English labels on more than one page; {len(warn)} rows with warnings")
    for lab, ids in sorted(coll.items(), key=lambda kv: -len(kv[1]))[:10]:
        print(f"  label {lab!r}: word_ids {', '.join(ids)}")


if __name__ == "__main__":
    main()
