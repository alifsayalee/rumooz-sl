"""
PSL Dictionary scraper (psl.org.pk) - for use under FESF's permission.

Crawl order:  /dictionary  ->  category pages  ->  word (concept) pages  ->  .mp4 videos
Each word page is a Next.js server-rendered page that embeds a JSON payload with:
  concept (English title, Urdu title, roman Urdu, gloss), category, and a list of
  "videos" (one per sign variant) with video_url, thumbnail, handshape, location, movement.

Output (default text-to-sign/data/raw/psl_dictionary):
  videos/<category-slug>/<concept-id>-<slug>[_v<n>].mp4
  manifest.jsonl   one JSON line per video (metadata + local path)
  manifest.csv     same, flat, for Excel
  failed.txt       pages/videos that failed (re-run the script to retry)
  missing_videos.txt  videos that do not exist on FESF's server (S3 "AccessDenied"/"NoSuchKey").
                      They are skipped on later runs; use --retry-missing to try them again.

Usage:
  pip install requests
  python psl_scraper.py                     # everything
  python psl_scraper.py --limit-words 10    # quick test: 10 words per category
  python psl_scraper.py --categories 1-adjectives 8-alphabet-urdu
  python psl_scraper.py --metadata-only     # skip video download
  python psl_scraper.py --retry-missing     # try the videos listed in missing_videos.txt again
Stop any time (Ctrl+C or close the window) and run the same command again later:
  finished words (listed in progress.txt) are skipped, half-downloaded videos (.part) are re-downloaded.
"""
import argparse, csv, json, os, re, sys, time
from pathlib import Path
import requests

BASE = "https://psl.org.pk"
HEADERS = {"User-Agent": "Mozilla/5.0 (PSL-FYP-research-scraper; NUST SEECS; with FESF permission)"}

CAT_RE  = re.compile(r'href="(/dictionary/(\d+-[^/"?#]+))"')
FLIGHT_RE = re.compile(r'self\.__next_f\.push\((\[.*?\])\)</script>', re.S)


BLOCKED_STREAK = 0
MAX_BLOCKED = 5   # stop the whole run after this many 403/429 in a row


class MissingFile(Exception):
    """The file does not exist on the server (not a block) - retrying will not help."""


def missing_reason(r):
    """FESF's videos are on Amazon S3 behind CloudFront. A missing or private file comes back as
    403/404 with a small S3 XML error (<Code>AccessDenied</Code> or <Code>NoSuchKey</Code>).
    A real block / rate limit looks different, so we can tell them apart."""
    if r.status_code not in (403, 404):
        return None
    if "xml" not in r.headers.get("Content-Type", "").lower():
        return None
    body = r.text[:2000]
    for code in ("AccessDenied", "NoSuchKey"):
        if f"<Code>{code}</Code>" in body:
            return f"{r.status_code} {code}"
    return None


def get(session, url, delay, tries=4, stream=False):
    global BLOCKED_STREAK
    for i in range(tries):
        try:
            r = session.get(url, timeout=60, stream=stream)
            if r.status_code == 200:
                BLOCKED_STREAK = 0
                time.sleep(delay)
                return r
            reason = missing_reason(r)
            if reason:                      # file missing on their server: no retry, not a block
                time.sleep(delay)
                raise MissingFile(reason)
            if r.status_code in (403, 429):
                BLOCKED_STREAK += 1
                if BLOCKED_STREAK >= MAX_BLOCKED:
                    sys.exit(f"\nSTOPPED: server returned {r.status_code} {BLOCKED_STREAK} times in a row. "
                             "Likely rate-limited. Wait, raise --delay, then re-run (it resumes).")
                wait = int(r.headers.get("Retry-After", 0) or 0) or 30 * (i + 1)
                print(f"   ({r.status_code}) backing off {wait}s"); time.sleep(wait); continue
            if r.status_code in (500, 502, 503, 504):
                time.sleep(10 * (i + 1)); continue
            r.raise_for_status()
        except requests.RequestException as e:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"failed: {url}")


def list_categories(session, delay):
    html = get(session, f"{BASE}/dictionary", delay).text
    seen, out = set(), []
    for path, slug in CAT_RE.findall(html):
        if slug not in seen:
            seen.add(slug); out.append(slug)
    return out


def list_words(session, cat_slug, delay):
    html = get(session, f"{BASE}/dictionary/{cat_slug}", delay).text
    word_re = re.compile(r'href="/dictionary/' + re.escape(cat_slug) + r'/(\d+-[^/"?#]+)"')
    seen, out = set(), []
    for w in word_re.findall(html):
        if w not in seen:
            seen.add(w); out.append(w)
    if re.search(r'[?&]page=\d', html):
        print(f"  ! {cat_slug}: pagination links detected - check that all words were found")
    return out


def decode_flight(html):
    """Join the Next.js RSC 'flight' chunks into one text blob."""
    parts = []
    for raw in FLIGHT_RE.findall(html):
        try:
            arr = json.loads(raw)
            if len(arr) > 1 and isinstance(arr[1], str):
                parts.append(arr[1])
        except json.JSONDecodeError:
            pass
    return "".join(parts)


def parse_word_page(html):
    blob = decode_flight(html)
    i = blob.find('{"videos":')
    if i != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(blob, i)
            return obj
        except json.JSONDecodeError:
            pass
    # fallback: just grab mp4 links
    urls = sorted(set(re.findall(r'https://[^"\\ ]+\.mp4', html)))
    return {"videos": [{"video_url": u} for u in urls], "concept": {}, "category": {}}


def title(d, key="title"):
    return (d or {}).get(key) if isinstance(d, dict) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "data" / "raw" / "psl_dictionary"),
                    help="output folder (default: text-to-sign/data/raw/psl_dictionary)")
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests (be polite)")
    ap.add_argument("--categories", nargs="*", help="only these category slugs, e.g. 1-adjectives")
    ap.add_argument("--limit-words", type=int, default=0, help="max words per category (testing)")
    ap.add_argument("--metadata-only", action="store_true")
    ap.add_argument("--retry-missing", action="store_true",
                    help="try again the videos listed in missing_videos.txt")
    args = ap.parse_args()

    out = Path(args.out); (out / "videos").mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.jsonl"
    # progress file = list of word pages that are FULLY finished (all their videos on disk).
    # Separate file for --metadata-only so a later full run still downloads the videos.
    progress_path = out / ("progress_meta.txt" if args.metadata_only else "progress.txt")
    done_pages = set()
    if progress_path.exists():
        done_pages = {l.strip() for l in progress_path.open(encoding="utf-8") if l.strip()}
    print(f"resume: {len(done_pages)} words already finished, skipping them")

    # videos known to be missing on FESF's server: video_url -> (page, reason)
    missing_path = out / "missing_videos.txt"
    missing = {}
    if missing_path.exists():
        for line in missing_path.open(encoding="utf-8"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                missing[parts[1]] = (parts[0], parts[2])
    retry_pages = {pg for pg, _ in missing.values()} if args.retry_missing else set()
    if missing:
        print(f"{len(missing)} videos known to be missing on FESF's server"
              + (" - retrying them" if args.retry_missing else " - skipping them (use --retry-missing to try again)"))

    def open_append(path):
        # if a previous run was killed mid-line, start on a fresh line
        if path.exists() and path.stat().st_size:
            with open(path, "rb") as f:
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    with open(path, "a", encoding="utf-8") as g: g.write("\n")
        return open(path, "a", encoding="utf-8")

    s = requests.Session(); s.headers.update(HEADERS)
    failed = open(out / "failed.txt", "a", encoding="utf-8")
    mf = open_append(manifest_path)
    pf = open_append(progress_path)
    new_words = 0

    try:
        cats = args.categories or list_categories(s, args.delay)
        print(f"{len(cats)} categories")
        for ci, cat in enumerate(cats, 1):
            try:
                words = list_words(s, cat, args.delay)
            except Exception as e:
                print(f"[cat FAIL] {cat}: {e}"); failed.write(f"category\t{cat}\t{e}\n"); continue
            if args.limit_words: words = words[: args.limit_words]
            todo = [w for w in words
                    if f"{BASE}/dictionary/{cat}/{w}" not in done_pages
                    or f"{BASE}/dictionary/{cat}/{w}" in retry_pages]
            print(f"[{ci}/{len(cats)}] {cat}: {len(words)} words, {len(todo)} to do")

            for w in todo:
                page = f"{BASE}/dictionary/{cat}/{w}"
                try:
                    data = parse_word_page(get(s, page, args.delay).text)
                except Exception as e:
                    print(f"   [page FAIL] {w}: {e}"); failed.write(f"page\t{page}\t{e}\n"); continue

                concept, category = data.get("concept") or {}, data.get("category") or {}
                videos = [v for v in data.get("videos", []) if v.get("video_url")]
                if not videos:
                    failed.write(f"novideo\t{page}\n")
                recs, all_ok, n_missing = [], True, 0
                for n, v in enumerate(videos):
                    suffix = f"_v{n+1}" if len(videos) > 1 else ""
                    local = out / "videos" / cat / f"{w}{suffix}.mp4"
                    local.parent.mkdir(parents=True, exist_ok=True)
                    url = v["video_url"]
                    if not args.metadata_only and not local.exists():
                        if url in missing and not args.retry_missing:
                            n_missing += 1        # known missing on their server: skip quietly
                            continue
                        tmp = local.with_suffix(".part")   # half-downloaded file; never counted as done
                        try:
                            r = get(s, url, args.delay, stream=True)
                            with open(tmp, "wb") as f:
                                for chunk in r.iter_content(1 << 16): f.write(chunk)
                            tmp.replace(local)            # only now does the .mp4 exist
                            missing.pop(url, None)        # it exists now (e.g. after --retry-missing)
                        except MissingFile as e:
                            n_missing += 1
                            missing[url] = (page, str(e))
                            print(f"   [video MISSING on FESF server] {w}: {e} - skipped, listed in missing_videos.txt")
                            continue
                        except Exception as e:
                            all_ok = False
                            print(f"   [video FAIL] {w}: {e}"); failed.write(f"video\t{v['video_url']}\t{e}\n")
                            continue
                    recs.append({
                        "page": page,
                        "concept_id": concept.get("id"),
                        "gloss": concept.get("id_gloss") or w.split("-", 1)[-1],
                        "english": concept.get("title") or v.get("title"),
                        "urdu": concept.get("title_secondary") or v.get("title_secondary"),
                        "roman_urdu": concept.get("title_roman") or v.get("title_roman"),
                        "category": category.get("title") or cat,
                        "category_urdu": category.get("title_secondary"),
                        "difficulty": concept.get("difficulty"),
                        "review_status": concept.get("review_status"),
                        "variant": n + 1,
                        "sign_variant": v.get("sign_variant"),
                        "handshape_dominant": title(v.get("dominant_shape")),
                        "handshape_non_dominant": title(v.get("non_dominant_shape")),
                        "location": title(v.get("location")),
                        "movement": title(v.get("movement")),
                        "movement_2": title(v.get("second_movement")),
                        "video_url": v["video_url"],
                        "thumbnail": v.get("thumbnail"),
                        "local_path": str(local.relative_to(out)) if not args.metadata_only else None,
                    })
                for rec in recs:
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                mf.flush()
                # a word counts as finished when every variant is downloaded or known to be missing
                if all_ok and page not in done_pages:
                    pf.write(page + "\n"); pf.flush(); os.fsync(pf.fileno())
                    done_pages.add(page); new_words += 1
                status = "ok " if all_ok and not n_missing else ("MISSING" if all_ok else "PARTIAL")
                print(f"   {status}  {w}  ({len(videos)} video{', %d missing' % n_missing if n_missing else ''})")
    except KeyboardInterrupt:
        print("\n\nStopped by you (Ctrl+C). Run the same command again later to continue.")
    finally:
        mf.close(); pf.close(); failed.close()
        with open(missing_path, "w", encoding="utf-8") as f:   # page <tab> video_url <tab> reason
            for url, (pg, why) in sorted(missing.items(), key=lambda x: x[1][0]):
                f.write(f"{pg}\t{url}\t{why}\n")
        if missing:
            print(f"{len(missing)} videos missing on FESF's server -> {missing_path.name} (report these to FESF)")
        write_csv(out, manifest_path)
        print(f"this run: {new_words} words finished | total finished: {len(done_pages)} -> {out.resolve()}")


def write_csv(out, manifest_path):
    """Flat CSV (utf-8-sig so Excel shows Urdu). De-duplicates repeated runs: last record per (page, variant) wins."""
    if not manifest_path.exists():
        return
    rows = {}
    for line in manifest_path.open(encoding="utf-8"):
        try:
            r = json.loads(line); rows[(r["page"], r["variant"])] = r
        except Exception:
            pass
    rows = list(rows.values())
    if rows:
        with open(out / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
