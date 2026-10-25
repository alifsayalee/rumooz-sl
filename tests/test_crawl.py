"""rumooz_ml/crawl.py: resume-before-fetch, retries, warnings, URL changes, dedup, variants (no network)."""
import hashlib
import json

import pytest

requests = pytest.importorskip("requests")

from rumooz_ml import crawl as C  # noqa: E402

BASE = "https://psl.org.pk/dictionary"


class FakeResp:
    def __init__(self, status=200, body=b""):
        self.status_code, self.body = status, body
        self.text = body.decode("utf-8", "replace")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            r = requests.Response()
            r.status_code = self.status_code
            raise requests.HTTPError(f"{self.status_code}", response=r)

    def iter_content(self, n):
        yield self.body


class FakeSession:
    """url -> list of responses to return in order (the last one repeats)."""

    def __init__(self, plan):
        self.plan = {u: list(v) for u, v in plan.items()}
        self.calls = []

    def get(self, url, **kw):
        self.calls.append(url)
        seq = self.plan[url]
        r = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(r, Exception):
            raise r
        return r


def _page(word_id, slug, cat="1-adjectives", video="", n_videos=1, extra=(), gloss=None):
    wp = C.parse_word_url(f"{BASE}/{cat}/{word_id}-{slug}")
    wp.video_url, wp.n_videos, wp.extra_video_urls = video, n_videos, list(extra)
    wp.gloss = gloss or slug
    return wp


def _crawl(tmp_path, pages, session, **kw):
    calls = []

    def fetcher(url):
        calls.append(url)
        return pages[url]

    logs = []
    rows = C.crawl(list(pages), tmp_path / "data", tmp_path / "data" / "index.csv", delay=0,
                   fetcher=fetcher, session=session, sleep=lambda s: None, log=logs.append, **kw)
    return rows, calls, logs


def test_parse_page_json_found_and_missing():
    vids = [{"title": "student", "title_secondary": "x", "title_roman": "t", "video_url": "https://v/a.mp4"},
            {"title": "student", "video_url": "https://v/b.mp4"}]
    blob = json.dumps({"videos": vids, "concept": {"id": 1}}, separators=(",", ":"))[1:-1]
    html = "<script>self.__next_f.push([1,\"" + blob.replace('"', '\\"') + "\"])</script>"
    wp = C.parse_word_url(f"{BASE}/24-classroom/4072-student")
    assert C.parse_page_json(html, wp) is True
    assert wp.n_videos == 2 and wp.video_url == "https://v/a.mp4" and wp.extra_video_urls == ["https://v/b.mp4"]
    wp2 = C.parse_word_url(f"{BASE}/24-classroom/4072-student")
    assert C.parse_page_json("<html>no data</html>", wp2) is False and wp2.n_videos is None


def test_finished_pages_are_skipped_before_fetch(tmp_path):
    url = f"{BASE}/1-adjectives/1-a"
    pages = {url: _page(1, "a", video="https://v/a.mp4")}
    s = FakeSession({"https://v/a.mp4": [FakeResp(body=b"AAA")]})
    rows, calls, _ = _crawl(tmp_path, pages, s)
    assert calls == [url] and rows[url]["sha256"] == hashlib.sha256(b"AAA").hexdigest()
    rows, calls, logs = _crawl(tmp_path, pages, s)  # resume
    assert calls == [] and len(s.calls) == 1
    assert "1 skipped" in logs[-1]
    (tmp_path / "data" / rows[url]["local_path"]).write_bytes(b"corrupt")  # file damaged -> not finished
    rows, calls, _ = _crawl(tmp_path, pages, s)
    assert calls == [url] and (tmp_path / "data" / rows[url]["local_path"]).read_bytes() == b"AAA"


def test_download_retries_with_backoff(tmp_path):
    waits = []
    s = FakeSession({"u": [FakeResp(503), requests.ConnectionError("reset"), FakeResp(body=b"ok")]})
    sha, n = C.download("u", tmp_path / "v.mp4", s, retries=4, backoff=2.0, sleep=waits.append, log=lambda *a: None)
    assert n == 2 and waits == [2.0, 4.0] and (tmp_path / "v.mp4").read_bytes() == b"ok"
    s404 = FakeSession({"u": [FakeResp(404)]})
    with pytest.raises(requests.HTTPError):
        C.download("u", tmp_path / "w.mp4", s404, sleep=waits.append, log=lambda *a: None)
    assert len(s404.calls) == 1  # 404 is not retried
    sdead = FakeSession({"u": [FakeResp(503)]})
    with pytest.raises(requests.HTTPError):
        C.download("u", tmp_path / "x.mp4", sdead, retries=2, sleep=lambda s: None, log=lambda *a: None)
    assert len(sdead.calls) == 3


def test_missing_videos_json_warns_loudly(tmp_path):
    url = f"{BASE}/1-adjectives/2-b"
    pages = {url: _page(2, "b", video="https://v/b.mp4", n_videos=None)}
    rows, _, logs = _crawl(tmp_path, pages, FakeSession({"https://v/b.mp4": [FakeResp(body=b"B")]}))
    assert rows[url]["warning"] == "no_videos_json" and rows[url]["n_videos"] == ""
    assert any("WARNING" in ln and "videos" in ln for ln in logs)
    assert "1 WARNINGS" in logs[-1]


def test_changed_video_url_is_redownloaded(tmp_path):
    url = f"{BASE}/1-adjectives/3-c"
    s = FakeSession({"https://v/c1.mp4": [FakeResp(body=b"old")], "https://v/c2.mp4": [FakeResp(body=b"new")]})
    _crawl(tmp_path, {url: _page(3, "c", video="https://v/c1.mp4")}, s)
    rows, calls, _ = _crawl(tmp_path, {url: _page(3, "c", video="https://v/c2.mp4")}, s, refresh=True)
    assert calls == [url] and rows[url]["video_url"] == "https://v/c2.mp4"
    assert (tmp_path / "data" / rows[url]["local_path"]).read_bytes() == b"new"
    assert rows[url]["sha256"] == hashlib.sha256(b"new").hexdigest()
    rows, calls, _ = _crawl(tmp_path, {url: _page(3, "c", video="https://v/c2.mp4")}, s, refresh=True)
    assert s.calls.count("https://v/c2.mp4") == 1  # same URL, file intact: no new download


def test_classes_keyed_by_word_id_and_duplicates_marked(tmp_path):
    pages = {
        f"{BASE}/45-insects/2599-fly-insect": _page(2599, "fly-insect", "45-insects", "https://v/f1.mp4", gloss="fly"),
        f"{BASE}/72-verbs/5045-fly": _page(5045, "fly", "72-verbs", "https://v/f2.mp4", gloss="fly"),
        f"{BASE}/77-textile/6688-fly-cloth": _page(6688, "fly-cloth", "77-textile", "https://v/f3.mp4", gloss="Fly"),
    }
    s = FakeSession({"https://v/f1.mp4": [FakeResp(body=b"insect")], "https://v/f2.mp4": [FakeResp(body=b"verb")],
                     "https://v/f3.mp4": [FakeResp(body=b"verb")]})  # same bytes as the verb page
    rows, _, _ = _crawl(tmp_path, pages, s)
    by_id = {r["word_id"] if isinstance(r["word_id"], str) else str(r["word_id"]): r for r in rows.values()}
    assert {r["class_key"] for r in rows.values()} == {"2599", "5045", "6688"}
    assert by_id["6688"]["duplicate_of"] == "5045" and by_id["5045"]["duplicate_of"] == ""
    assert all(r["label_n_pages"] == 3 for r in rows.values())
    assert C.label_collisions(rows) == {"fly": ["2599", "5045", "6688"]}
    reread = C.read_index(tmp_path / "data" / "index.csv")
    assert {r["duplicate_of"] for r in reread.values()} == {"", "5045"}


def test_all_variants_option(tmp_path):
    url = f"{BASE}/72-verbs/4981-do"
    page = _page(4981, "do", "72-verbs", "https://v/do1.mp4", n_videos=2, extra=["https://v/do2.mp4"])
    s = FakeSession({"https://v/do1.mp4": [FakeResp(body=b"one")], "https://v/do2.mp4": [FakeResp(body=b"two")]})
    rows, _, _ = _crawl(tmp_path, {url: page}, s)  # default: main video only
    assert "https://v/do2.mp4" not in s.calls and not rows[url].get("variant_local_paths")
    rows, calls, _ = _crawl(tmp_path, {url: page}, s, all_variants=True)  # row incomplete for variants -> fetched
    assert calls == [url]
    vp = rows[url]["variant_local_paths"]
    assert vp == "raw/psl_dictionary/72-verbs/4981-do__v2.mp4"
    assert (tmp_path / "data" / vp).read_bytes() == b"two"
    assert rows[url]["variant_sha256s"] == hashlib.sha256(b"two").hexdigest()
    _, calls, _ = _crawl(tmp_path, {url: page}, s, all_variants=True)
    assert calls == []
