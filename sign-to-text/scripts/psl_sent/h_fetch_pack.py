r"""Stage H (PSL_SENTENCE_PLAN.md, Addendum 66, H.1): the HFAD replication archives -> one pack.

    python -I scripts/psl_sent/h_fetch_pack.py --out <dir> --b-pack <psl_sent_b_points_v1.npz> [--procs 4]
        [--zip-dir <dir with archives already there>] [--only person101_front ...] [--limit N] [--no-pack]

Per archive (one person, one camera; fetched from the release, read in place, deleted when its part file exists):
every JSON entry goes through the steps person205 and person255 went through, in memory:
  1. h_data.entry_arrays       frames -> 75 body and hand points, pose visibility, time stamps
                               (scripts/hfad_rep_to_npz.py's reading; then float16 as that script stores them)
  2. h_data.drop_frames        NEW (Addendum 66): frames with a time stamp not later than the one before, and exact
                               repeats in a clip faster than 35 frames a second
  3. rep12_fix_glitches        bad_masks + repair on the float16 points (the rule of HFAD_REP12_PLAN.md, unchanged)
  4. psl_data_common.segment_sign   start and end of the signing part (the clip index's rule, repeats=False)
  5. b_packing.resample_raw_25      missing rule, 25 a second by the time stamps, the 49 points
-> <out>/parts/<person>_<camera>.npz (the clips at 25 fps and one row of numbers per clip).

Then:
  check   the parts of person205_front and person255_front against the same clips of the frozen stage-B pack
          (--b-pack): frames, cut points and every stored number. They are NOT packed.
  pack    <out>/psl_sent_h_points_v1.npz from the other parts (rumooz_ml.psl_sent.b_packing.StreamingPackWriter),
          key h/<person>_<camera>/pk-hfad-1_<gloss>, signer = person, source hfad_rep, group hfad:<gloss>, gloss /
          lemma = the lemma of that HFAD entry in the stage-B pack ('' when it has none), flags: the cut rule's
          flag, 'hfad_sentence' for the sentence entries, 'no_b_row' for an entry the stage-B pack does not have.
          Every clip is read back through pack.PointsPack -> pack.prepare -> features.to_features.
  writes  psl_sent_h_points_v1_manifest.csv (one row per clip) and h_pack_summary.json (per archive: bytes,
          SHA-256, entries, frame rates, dropped frames, hands found, repairs; the check; the totals).
Exit codes: 0 done, 2 refused, 3 technical failure. Points only; nothing here goes into git.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import psl_data_common as C  # noqa: E402   (the cut rule, not edited)
import rep12_fix_glitches as G  # noqa: E402   (the repair rule, not edited)
from rumooz_ml.psl_sent import h_data as H  # noqa: E402
from rumooz_ml.psl_sent.b_packing import StreamingPackWriter, resample_raw_25, to25  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402

try:
    import orjson
    _loads = orjson.loads
except Exception:  # noqa: BLE001
    _loads = json.loads

NUM = ("frames_file", "dropped_time", "dropped_repeat", "frames_kept", "frames_25", "width", "height", "sign_start",
       "sign_end", "segment_ok", "glitch_frames", "swapped_frames", "bad_runs", "repaired_frames", "long_runs",
       "long_run_frames", "bad_frames_after", "usual_side", "left_hand_frames", "right_hand_frames", "pose_frames",
       "left_hand_25", "right_hand_25")
FLT = ("fps_file", "fps_kept", "duration_s")
STR = ("gloss", "reason", "note", "model")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ one clip through the chain
def clip_from_arrays(lm, vis, t_ms, width: int, height: int) -> dict | None:
    """Steps 2 to 5 of the module docstring. -> None for a clip with no frame, else the 25 fps clip and its numbers."""
    lm, vis, t_ms, dinfo = H.drop_frames(lm, vis, t_ms)
    t = int(len(lm))
    if t == 0:
        return None
    fps = H.span_fps(t_ms)
    lm16 = lm.astype(np.float16)                                   # as hfad_rep_to_npz / save_clip_v2 stored them
    vis32 = np.nan_to_num(vis, nan=0.0).astype(np.float16).astype(np.float32)
    m = G.bad_masks(lm16, width, height)
    try:
        fixed, rinfo = G.repair(lm16, m["bad"])
    except ValueError:                                             # a bad run covers the whole file
        fixed = lm16
        rinfo = {"runs": 1, "repaired_runs": 0, "repaired_frames": 0, "long_runs": 1, "long_run_frames": t,
                 "longest_run": t, "repaired": []}
    if rinfo["repaired_runs"] == 0:
        fixed = lm16
    m2 = G.bad_masks(fixed, width, height)
    lm32 = fixed.astype(np.float32)
    seg = C.segment_sign(lm32, fps, width or 1, height or 1, repeats=False)
    ok = int(seg["segment_ok"])
    a, b = (int(seg["sign_start"]), int(seg["sign_end"])) if ok else (0, t - 1)
    fps_idx = float(f"{fps:.3f}") if np.isfinite(fps) else 25.0     # the clip index stores fmt(fps, 3)
    if not fps_idx > 0:
        fps_idx = 25.0
    xy, vis25, t25, src_t = resample_raw_25(lm32[:, :75, :2], vis32, t_ms, fps_idx)
    n25 = int(len(xy))
    s25, e25 = to25(src_t, a, n25), to25(src_t, b, n25)
    found = C.hands_found(lm32)
    xy16 = xy.astype(np.float16)
    return {"xy": xy16, "vis": vis25.astype(np.float16), "t_ms": np.asarray(t25, np.float64),
            "frames_file": dinfo["frames_file"], "dropped_time": dinfo["dropped_time"],
            "dropped_repeat": dinfo["dropped_repeat"], "frames_kept": t, "frames_25": n25, "width": int(width),
            "height": int(height), "sign_start": s25, "sign_end": max(s25, e25), "segment_ok": ok,
            "reason": str(seg["reason"]), "note": str(seg["note"]), "glitch_frames": int(m["glitch"].sum()),
            "swapped_frames": int(m["swapped"].sum()), "bad_runs": int(rinfo["runs"]),
            "repaired_frames": int(rinfo["repaired_frames"]), "long_runs": int(rinfo["long_runs"]),
            "long_run_frames": int(rinfo["long_run_frames"]), "bad_frames_after": int(m2["bad"].sum()),
            "usual_side": int(m["usual"]), "left_hand_frames": int(found[:, 0].sum()),
            "right_hand_frames": int(found[:, 1].sum()),
            "pose_frames": int((~np.isnan(lm32[:, :33, 0]).all(axis=1)).sum()),
            "left_hand_25": int(np.isfinite(xy16[:, 33, 0]).sum()), "right_hand_25": int(np.isfinite(xy16[:, 54, 0]).sum()),
            "fps_file": float(dinfo["fps_file"]), "fps_kept": float(fps),
            "duration_s": round(float(t_ms[-1] - t_ms[0]) / 1000.0, 3)}


# ------------------------------------------------------------------ one archive -> one part file
def download(person: str, camera: str, dst: Path, tries: int = 6) -> None:
    url, want = H.archive_url(person, camera), H.ARCHIVES[(person, camera)]
    for k in range(tries):
        try:
            tmp = dst.with_name(dst.name + ".part")
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}),
                                        timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            if tmp.stat().st_size != want:
                raise OSError(f"{tmp.stat().st_size} bytes, the release lists {want}")
            tmp.replace(dst)
            return
        except Exception as e:  # noqa: BLE001
            print(f"  [{person}_{camera}] download try {k + 1} failed: {e!r}", flush=True)
            time.sleep(20 * (k + 1))
    raise OSError(f"could not fetch {url}")


def part_path(out: Path, person: str, camera: str) -> Path:
    return out / "parts" / f"{person}_{camera}.npz"


def process_archive(job) -> dict:
    person, camera, out, zip_dir, work, limit = job
    out, work = Path(out), Path(work)
    part = part_path(out, person, camera)
    side = part.with_suffix(".json")
    if part.exists() and side.exists():
        return json.loads(side.read_text(encoding="utf-8"))
    t0 = time.time()
    name = H.archive_name(person, camera)
    local = Path(zip_dir) / name if zip_dir else None
    fetched = False
    if local is None or not local.exists():
        local = work / name
        if not local.exists():
            download(person, camera, local)
            fetched = True
    nbytes, digest = local.stat().st_size, sha256_file(local)
    t_dl = time.time() - t0
    xs, vs, ts, offs, rows = [], [], [], [0], []
    skipped, empty, bad_desc, models = [], [], [], Counter()
    failed, twice, seen = [], [], set()
    with zipfile.ZipFile(local) as z:
        infos = sorted(z.infolist(), key=lambda i: i.filename)
        for info in infos:
            mm = H.ENTRY.match(Path(info.filename).name)
            if not mm or mm.group(3) != person or mm.group(4) != camera:
                if not info.is_dir():
                    skipped.append(info.filename)
                continue
            stem, gloss = mm.group(1), mm.group(2)
            if gloss in seen:                       # the same entry twice in one archive: the first one is kept
                twice.append(info.filename)
                continue
            seen.add(gloss)
            try:                                    # one unreadable entry must not end the session: it is listed
                d = _loads(z.read(info))
                meta = d["metadata"]
                lm, vis, t_ms, w, h = H.entry_arrays(d)
                del d
                c = clip_from_arrays(lm, vis, t_ms, w, h)
            except Exception as e:  # noqa: BLE001
                failed.append({"entry": gloss, "error": repr(e)[:200]})
                continue
            models[str(meta.get("model"))] += 1
            if meta.get("description") != stem:
                bad_desc.append(stem)
            if c is None:
                empty.append(gloss)
                continue
            xs.append(c.pop("xy"))
            vs.append(c.pop("vis"))
            ts.append(c.pop("t_ms"))
            offs.append(offs[-1] + c["frames_25"])
            c["gloss"], c["model"] = gloss, str(meta.get("model"))
            rows.append(c)
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise RuntimeError(f"{name}: no entry read (skipped {len(skipped)})")
    part.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"xy": np.concatenate(xs), "vis": np.concatenate(vs), "t_ms": np.concatenate(ts),
              "offsets": np.asarray(offs, np.int64)}
    for k in NUM:
        arrays[k] = np.asarray([r[k] for r in rows], np.int64)
    for k in FLT:
        arrays[k] = np.asarray([r[k] for r in rows], np.float64)
    for k in STR:
        arrays[k] = np.asarray([r[k] for r in rows], dtype=str)
    tmp = part.with_name(part.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, part)
    fr = np.array([r["frames_kept"] for r in rows])
    fps = np.array([r["fps_file"] for r in rows])
    summ = {"person": person, "camera": camera, "archive": name, "bytes": int(nbytes), "sha256": digest,
            "entries": len(rows), "glosses": len({r["gloss"] for r in rows}), "skipped_members": len(skipped),
            "empty_entries": empty, "failed_entries": failed, "entries_twice": twice,
            "description_mismatch": len(bad_desc), "models": dict(models),
            "sizes": dict(Counter(f"{r['width']}x{r['height']}" for r in rows)),
            "frames_file": int(sum(r["frames_file"] for r in rows)), "frames_kept": int(fr.sum()),
            "frames_25": int(offs[-1]), "dropped_time": int(sum(r["dropped_time"] for r in rows)),
            "dropped_repeat": int(sum(r["dropped_repeat"] for r in rows)),
            "clips_with_dropped_frames": int(sum(1 for r in rows if r["dropped_time"] or r["dropped_repeat"])),
            "fps_file": {"min": float(np.nanmin(fps)), "median": float(np.nanmedian(fps)), "max": float(np.nanmax(fps)),
                         "clips_over_35": int((fps > H.FAST_FPS).sum()), "clips_over_70": int((fps > 70).sum())},
            "fps_kept_max": float(np.nanmax([r["fps_kept"] for r in rows])),
            "left_hand_share": round(sum(r["left_hand_frames"] for r in rows) / max(1, int(fr.sum())), 4),
            "right_hand_share": round(sum(r["right_hand_frames"] for r in rows) / max(1, int(fr.sum())), 4),
            "pose_share": round(sum(r["pose_frames"] for r in rows) / max(1, int(fr.sum())), 4),
            "clips_no_hand_frame": int(sum(1 for r in rows if r["left_hand_frames"] + r["right_hand_frames"] == 0)),
            "segment_ok": int(sum(r["segment_ok"] for r in rows)),
            "segment_reasons": dict(Counter(r["reason"] for r in rows if r["reason"])),
            "usual_side": dict(Counter(str(r["usual_side"]) for r in rows)),
            "glitch_frames": int(sum(r["glitch_frames"] for r in rows)),
            "swapped_frames": int(sum(r["swapped_frames"] for r in rows)),
            "repaired_frames": int(sum(r["repaired_frames"] for r in rows)),
            "long_runs": int(sum(r["long_runs"] for r in rows)),
            "long_run_frames": int(sum(r["long_run_frames"] for r in rows)),
            "bad_frames_after": int(sum(r["bad_frames_after"] for r in rows)),
            "clips_with_bad_frames": int(sum(1 for r in rows if r["glitch_frames"] or r["swapped_frames"])),
            "limit": int(limit), "seconds_download": round(t_dl, 1), "seconds": round(time.time() - t0, 1)}
    side.write_text(json.dumps(summ, indent=1), encoding="utf-8")
    if fetched:
        local.unlink(missing_ok=True)
    print(f"  [{person}_{camera}] {len(rows)} entries, {summ['frames_25']} frames at 25 fps, fps median "
          f"{summ['fps_file']['median']:.1f} max {summ['fps_file']['max']:.1f}, dropped {summ['dropped_time']} + "
          f"{summ['dropped_repeat']}, hands L {summ['left_hand_share']:.2f} R {summ['right_hand_share']:.2f}, "
          f"cut ok {summ['segment_ok']}, repaired {summ['repaired_frames']} frames, {summ['seconds']:.0f} s", flush=True)
    return summ


# ------------------------------------------------------------------ the check against the stage-B pack
def same16(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def check_old(out: Path, b_pack: Path, ginfo: dict) -> dict:
    """The parts of the two archives we already hold against their clips in the stage-B pack. A sentence entry is
    stored whole in the stage-B pack (b_clip_index.hfad_rows), so its cut is compared with (0, last frame, 1)."""
    res = {}
    with np.load(b_pack, allow_pickle=False) as z:
        keys = [str(k) for k in z["key"]]
        idx = {k: i for i, k in enumerate(keys)}
        offs, ss, se, sok = z["offsets"], z["sign_start"], z["sign_end"], z["segment_ok"]
        need = [p for p, c in H.OLD_FRONT if part_path(out, p, c).exists()]
        if not need:
            return {}
        bxy, bvis = z["xy"], z["vis"]
    for person, camera in H.OLD_FRONT:
        pp = part_path(out, person, camera)
        if not pp.exists():
            continue
        with np.load(pp, allow_pickle=False) as p:
            po, pxy, pvis = p["offsets"], p["xy"], p["vis"]
            gl, ps, pe, pok = [str(g) for g in p["gloss"]], p["sign_start"], p["sign_end"], p["segment_ok"]
            dropped = p["dropped_time"] + p["dropped_repeat"]
        r = {"entries": len(gl), "in_b_pack": 0, "identical": 0, "same_points_other_cut": 0, "other_frames": 0,
             "other_points": 0, "not_in_b_pack": 0, "differing": [], "differing_with_dropped_frames": 0}
        for i, g in enumerate(gl):
            j = idx.get(f"{person}/{H.FILE_PREFIX}{g}")
            if j is None:
                r["not_in_b_pack"] += 1
                continue
            r["in_b_pack"] += 1
            a, b = int(offs[j]), int(offs[j + 1])
            mine, mine_v = pxy[int(po[i]):int(po[i + 1])], pvis[int(po[i]):int(po[i + 1])]
            cut = whole_cut(len(mine)) if is_sentence(ginfo, g) else (int(ps[i]), int(pe[i]), int(pok[i]))
            if len(mine) != b - a:
                kind = "other_frames"
            elif not same16(mine, bxy[a:b]):
                kind = "other_points"
            elif cut != (int(ss[j]), int(se[j]), int(sok[j])) or \
                    not same16(mine_v[:, [0, 11, 12, 13, 14, 15, 16]], bvis[a:b][:, [0, 11, 12, 13, 14, 15, 16]]):
                kind = "same_points_other_cut"
            else:
                r["identical"] += 1
                continue
            r[kind] += 1
            r["differing_with_dropped_frames"] += int(dropped[i] > 0)
            if len(r["differing"]) < 40:
                r["differing"].append({"gloss": g, "kind": kind, "frames": [int(len(mine)), b - a],
                                       "cut": [list(cut), [int(ss[j]), int(se[j]), int(sok[j])]],
                                       "dropped": int(dropped[i])})
        res[f"{person}_{camera}"] = r
    return res


def is_sentence(ginfo: dict, gloss: str) -> bool:
    return (ginfo.get(gloss) or {}).get("source") == "hfad_sentence"


def whole_cut(n25: int) -> tuple[int, int, int]:
    """A sentence entry is kept whole, as b_clip_index.hfad_rows does: (0, last frame, cut trusted)."""
    return 0, max(0, int(n25) - 1), 1


def b_gloss_info(b_pack: Path) -> dict:
    """HFAD gloss -> {'source': 'hfad' | 'hfad_sentence', 'lemma'} from the stage-B pack (any of its three signers)."""
    out = {}
    with np.load(b_pack, allow_pickle=False) as z:
        for k, s, lem in zip(z["key"], z["source"], z["lemma"]):
            s = str(s)
            if s not in ("hfad", "hfad_sentence"):
                continue
            g = H.gloss_of_b_key(str(k))
            if g is None:
                continue
            cur = out.setdefault(g, {"source": s, "lemma": str(lem)})
            if cur["source"] != s or (str(lem) and cur["lemma"] and cur["lemma"] != str(lem)):
                raise SystemExit(f"stage-B pack: HFAD entry {g} has two sources or lemmas")
            if str(lem) and not cur["lemma"]:
                cur["lemma"] = str(lem)
    return out


# ------------------------------------------------------------------ the pack
def build_pack(out: Path, jobs: list, ginfo: dict, verify: int) -> dict:
    pack_path = out / H.H_PACK
    w = StreamingPackWriter(pack_path, out / "h_pack_work")
    man = []
    for person, camera in jobs:
        with np.load(part_path(out, person, camera), allow_pickle=False) as p:
            po, pxy, pvis, pt = p["offsets"], p["xy"], p["vis"], p["t_ms"]
            cols = {k: p[k] for k in (*NUM, *FLT, *STR)}
        for i, g in enumerate(str(x) for x in cols["gloss"]):
            a, b = int(po[i]), int(po[i + 1])
            gi = ginfo.get(g)
            flags = []
            s25, e25, ok = int(cols["sign_start"][i]), int(cols["sign_end"][i]), int(cols["segment_ok"][i])
            if is_sentence(ginfo, g):
                s25, e25, ok = whole_cut(b - a)
            if not ok:
                flags.append("segment_not_ok:" + str(cols["reason"][i]))
            if gi is None:
                flags.append("no_b_row")
            elif gi["source"] == "hfad_sentence":
                flags.append("hfad_sentence")
            lemma = gi["lemma"] if (gi and gi["source"] == "hfad") else ""
            key = H.clip_key(person, camera, g)
            w.add(pxy[a:b].astype(np.float32), pvis[a:b].astype(np.float32), pt[a:b], key=key, signer=person,
                  gloss=lemma, src_path=f"{H.archive_name(person, camera)}!{H.FILE_PREFIX}{g}_{person}_{camera}",
                  fps=25.0, width=int(cols["width"][i]), height=int(cols["height"][i]),
                  sign_start=s25, sign_end=e25, segment_ok=bool(ok), source=H.SRC_H, label="", lemma=lemma, group=f"hfad:{g}",
                  repetition=0, flags=";".join(flags), file_start=0, file_end=int(cols["frames_kept"][i]) - 1,
                  src_sha256="")
            row = {"key": key, "person": person, "camera": camera, "gloss": g, "lemma": lemma,
                   "b_source": gi["source"] if gi else "", "flags": ";".join(flags)}
            row.update({k: (int(cols[k][i]) if k in NUM else float(cols[k][i]) if k in FLT else str(cols[k][i]))
                        for k in (*NUM, *FLT, "reason", "note")})
            row.update(sign_start=s25, sign_end=e25, segment_ok=ok)
            man.append(row)
    info = w.close({"stage": "H", "plan": H.PLAN, "kind": "HFAD replications, the maintainer's points (release "
                    + H.RELEASE_TAG + ")", "archives": [f"{p}_{c}" for p, c in jobs],
                    "steps": "h_data.entry_arrays, h_data.drop_frames, rep12_fix_glitches.repair, "
                             "psl_data_common.segment_sign, b_packing.resample_raw_25"})
    pack = PointsPack(pack_path)
    mism = []
    for m in man[::max(1, verify)]:
        feats = to_features(prepare(pack.raw(m["key"])).seq)
        if len(feats) != m["frames_25"] or feats.shape[1:] != (191,) or not np.isfinite(feats).all():
            mism.append(m["key"])
    del pack
    if mism:
        raise RuntimeError(f"{len(mism)} clips do not read back as written: {mism[:5]}")
    digest = sha256_file(pack_path)
    (out / (H.H_PACK + ".sha256")).write_text(f"{digest}  {H.H_PACK}\n", encoding="utf-8")
    mp = out / (Path(H.H_PACK).stem + "_manifest.csv")
    with open(mp, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(man[0]))
        wr.writeheader()
        wr.writerows(man)
    words = [m for m in man if m["lemma"]]
    per_gloss = Counter(m["gloss"] for m in words)
    people = {}
    for m in words:
        people.setdefault(m["gloss"], set()).add(m["person"])
    return {"pack": H.H_PACK, "pack_sha256": digest, "pack_bytes": pack_path.stat().st_size,
            "n_clips": info["n_clips"], "n_frames_25": info["n_frames"], "manifest": mp.name,
            "manifest_sha256": sha256_file(mp), "clips_with_lemma": len(words),
            "glosses_with_lemma": len(per_gloss), "lemmas": len({m["lemma"] for m in words}),
            "clips_sentence": sum(1 for m in man if "hfad_sentence" in m["flags"]),
            "clips_no_b_row": sum(1 for m in man if "no_b_row" in m["flags"]),
            "people_per_gloss": dict(sorted(Counter(len(v) for v in people.values()).items())),
            "clips_per_gloss": {"min": min(per_gloss.values()), "median": float(np.median(list(per_gloss.values()))),
                                "max": max(per_gloss.values())} if per_gloss else {},
            "clips_by_person": dict(sorted(Counter(m["person"] for m in man).items())),
            "clips_by_camera": dict(sorted(Counter(m["camera"] for m in man).items())),
            "clips_under_6_frames": [m["key"] for m in man if m["frames_25"] < 6], "verified_every": verify}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--b-pack", required=True, help="the frozen stage-B pack (the check and the lemmas)")
    ap.add_argument("--zip-dir", default=None, help="archives already on disk (they are not deleted)")
    ap.add_argument("--work", default=None, help="where fetched archives are kept until read (default <out>/zips)")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="<person>_<camera> ... (a trial)")
    ap.add_argument("--limit", type=int, default=0, help="TRIAL ONLY: the first N entries of each archive")
    ap.add_argument("--no-pack", action="store_true", help="parts and the check only")
    ap.add_argument("--verify", type=int, default=1)
    ap.add_argument("--pack-old", action="store_true",
                    help="TRIAL ONLY: also pack person205_front / person255_front (they are in the stage-B pack)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    work = Path(a.work) if a.work else out / "zips"
    work.mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    if not Path(a.b_pack).exists():
        print(f"REFUSED: {a.b_pack} missing")
        return 2
    todo = sorted(H.ARCHIVES)
    if a.only is not None:
        want = set(a.only)
        todo = [k for k in todo if f"{k[0]}_{k[1]}" in want]
        if len(todo) != len(want):
            print(f"REFUSED: --only names an archive that is not in the release list: {sorted(want)}")
            return 2
    t0 = time.time()
    print(f"{len(todo)} archives, {sum(H.ARCHIVES[k] for k in todo) / 1e9:.2f} GB; json parser {_loads.__module__}; "
          f"{a.procs} processes", flush=True)
    jobs = [(p, c, str(out), a.zip_dir, str(work), a.limit) for p, c in
            sorted(todo, key=lambda k: -H.ARCHIVES[k])]                 # the big ones first
    try:
        if a.procs > 1 and len(jobs) > 1:
            with Pool(a.procs, maxtasksperchild=1) as pool:
                summs = list(pool.imap_unordered(process_archive, jobs))
        else:
            summs = [process_archive(j) for j in jobs]
    except Exception as e:  # noqa: BLE001
        print(f"TECHNICAL FAILURE: {e!r}", flush=True)
        return 3
    summs = sorted(summs, key=lambda s: (s["person"], s["camera"]))
    print(f"parts done in {(time.time() - t0) / 60:.1f} min", flush=True)
    for sm in summs:
        if sm.get("failed_entries") or sm.get("entries_twice") or sm.get("empty_entries"):
            print(f"NOTE {sm['person']}_{sm['camera']}: unreadable entries {sm.get('failed_entries')}; twice "
                  f"{sm.get('entries_twice')}; empty {sm.get('empty_entries')}", flush=True)
    ginfo = b_gloss_info(Path(a.b_pack))
    check = check_old(out, Path(a.b_pack), ginfo)
    for name, r in check.items():
        print(f"check {name}: {r['identical']} of {r['in_b_pack']} clips identical to the stage-B pack; other cut "
              f"{r['same_points_other_cut']}, other points {r['other_points']}, other frame count {r['other_frames']}; "
              f"not in the stage-B pack {r['not_in_b_pack']}", flush=True)
    summary = {"plan": H.PLAN, "release": H.RELEASE_TAG, "archives": summs, "check_against_stage_b_pack": check,
               "limit": a.limit, "pack_old_trial": bool(a.pack_old), "b_pack_sha256": sha256_file(a.b_pack)}
    if not a.no_pack:
        new = [k for k in todo if a.pack_old or k not in H.OLD_FRONT]
        if new:
            try:
                summary["pack"] = build_pack(out, new, ginfo, a.verify)
            except Exception as e:  # noqa: BLE001
                print(f"TECHNICAL FAILURE while packing: {e!r}", flush=True)
                (out / "h_pack_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
                return 3
            p = summary["pack"]
            print(f"packed {p['n_clips']} clips, {p['n_frames_25']} frames at 25 fps, {p['pack_bytes'] / 1e6:.1f} MB, "
                  f"sha256 {p['pack_sha256']}; with a lemma {p['clips_with_lemma']} clips of {p['glosses_with_lemma']} "
                  f"entries ({p['lemmas']} lemmas); people per entry {p['people_per_gloss']}; by person "
                  f"{p['clips_by_person']}; by camera {p['clips_by_camera']}", flush=True)
    (out / "h_pack_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"all done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
