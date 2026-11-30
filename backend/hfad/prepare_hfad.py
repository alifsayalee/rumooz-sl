"""
Step 0 for HFAD: download the videos + word list and write data/hfad/raw/manifest.jsonl.

    python backend/hfad/prepare_hfad.py              # download (resumable), unzip, write manifest
    python backend/hfad/prepare_hfad.py --manifest-only

The word list (pk-dictionary-mapping.json) gives each video its English and Urdu words.
English words carry a sense in brackets, e.g. "bank(institution)", "you(formal-آپ)"; the manifest
keeps the original list and a clean one ("bank", "you") for the text box lookup.
13 short phrase videos have no entry in the word list; they get category "HFAD Phrases".
"""
import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

import hfad_config as H


def download(url, dest, expected=None):
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected is None or dest.stat().st_size == expected):
        print(f"have {dest.name}")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists():                       # unfinished earlier download under the final name
        dest.replace(part)
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        if have and r.status_code != 206:   # server ignored the range: start again
            have = 0
        total = int(r.headers.get("content-length", 0)) + have
        with part.open("ab" if have else "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                have += len(chunk)
                print(f"\r  {dest.name}: {have / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    if expected and part.stat().st_size != expected:
        sys.exit(f"{dest.name}: got {part.stat().st_size} bytes, expected {expected}. Run again to resume.")
    part.replace(dest)


def unzip(zip_path, out_dir):
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith(".mp4")]
        todo = [n for n in names if not (out_dir / Path(n).name).exists()]
        out_dir.mkdir(parents=True, exist_ok=True)
        for n in todo:
            (out_dir / Path(n).name).write_bytes(z.read(n))
    print(f"videos: {len(names)} in zip, {len(todo)} newly extracted -> {out_dir}")


EXTRA_EN = {"i(me)": ["me"]}        # bracket means "also" here, not a word sense


def clean_words(tokens):
    """'bank(institution)' -> 'bank'. Drops letter names and single characters."""
    out = []
    for t in tokens:
        if "letter" in t:
            continue
        base = re.sub(r"\(.*?\)", "", t).strip().lower()
        base = re.sub(r"\s+", " ", base)
        keep = (len(base) > 1 or base.isdigit() or base == "i") and base not in ("an", "the")   # "i" = pronoun i(me); articles are never signed alone
        if base and keep and base not in out:
            out.append(base)
        for extra in EXTRA_EN.get(t, []):
            if extra not in out:
                out.append(extra)
    return out


def category_for(name, en):
    if "letter" in name or (en and all(len(t) == 1 and not t.isascii() for t in en)):   # Urdu letters
        return "HFAD Alphabet"         # frontend lookup never uses alphabet entries as words
    if re.fullmatch(r"\d+", name):
        return "HFAD Numbers"
    return "HFAD"


def build_manifest():
    mapping = json.loads((H.DOWNLOAD_DIR / "pk-dictionary-mapping.json").read_text(encoding="utf-8"))
    entries = {m["label"]: m for block in mapping for m in block["mapping"] if "label" in m}
    videos = sorted(H.VIDEOS_DIR.glob(f"{H.PREFIX}*.mp4"))
    recs = []
    for v in videos:
        name = v.stem[len(H.PREFIX):]
        m = entries.get(v.stem)
        tok = (m or {}).get("token", {})
        en, ur = tok.get("en", []), tok.get("ur", [])
        words = clean_words(en)
        recs.append({
            "id": name, "gloss": name, "label": v.stem,
            "english": "/".join(words) if words else None,
            "english_tokens": en, "urdu": ur[0] if ur else None, "urdu_tokens": ur,
            "category": category_for(name, en) if m else "HFAD Phrases",
            "variant": 1, "local_path": v.relative_to(H.HFAD_DIR).as_posix(),
            "source": H.SOURCE, "license": H.LICENSE,
        })
    H.MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with H.MANIFEST.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    no_words = [r["id"] for r in recs if r["category"] == "HFAD Phrases"]
    no_video = sorted(set(entries) - {v.stem for v in videos})
    print(f"manifest: {len(recs)} videos -> {H.MANIFEST}")
    print(f"  {len(no_words)} phrase videos without a word-list entry: {', '.join(no_words)}")
    print(f"  {len(no_video)} word-list entries without a video: {', '.join(no_video)}")


def load_manifest():
    if not H.MANIFEST.exists():
        sys.exit(f"{H.MANIFEST} not found. Run: python backend/hfad/prepare_hfad.py")
    return [json.loads(l) for l in H.MANIFEST.open(encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest-only", action="store_true", help="skip download / unzip")
    args = ap.parse_args()
    if not args.manifest_only:
        download(H.VIDEOS_ZIP_URL, H.DOWNLOAD_DIR / "pk-hfad-1.videos-mp4.zip", H.VIDEOS_ZIP_BYTES)
        download(H.MAPPING_URL, H.DOWNLOAD_DIR / "pk-dictionary-mapping.json")
        unzip(H.DOWNLOAD_DIR / "pk-hfad-1.videos-mp4.zip", H.VIDEOS_DIR)
    build_manifest()


if __name__ == "__main__":
    main()
