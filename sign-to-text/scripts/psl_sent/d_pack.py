r"""Stage D extra point pack (PSL_SENTENCE_PLAN.md, Addendum 15): every W34 clip (training AND test signers,
flagged) and every WLPSL clip, in the stage-B pack format, built with the stage-B packing code path. The frozen
stage-B pack is not touched; training and tests read both.

    .venv\Scripts\python -I scripts\psl_sent\d_pack.py

Inputs: configs/psl_sent/d_words.csv and d_signers.json (d_prepare.py), the W34 point files
(D:\tools\rumooz_night\words34\points\<word>\Person_0xx_sample_NN.npz, --w34) and the WLPSL point files of the common
extractor (data/landmarks/tasks_full/wlpsl/<word>/<n>.npz, --wlpsl; refuses unless all 248 exist).
Per file, as b_pack.py does for a dictionary repetition: the WHOLE file is one clip (start 0, end T-1); its signing
part (sign_start / sign_end) comes from the same rule that cuts each repetition of a dictionary video
(b_reps._sub_cut = psl_data_common.segment_sign with repeats=True, flag rep_cut_unsure when the rule is unsure ->
segment_ok 0, used whole at inner joins); b_packing.resample_raw_25 (missing rule on the source frames, 25 fps,
49 points, float16); sign marks mapped by b_packing.to25; StreamingPackWriter. fps from the file's meta (W34: 30,
an assumption of the converter, plan D.1).
Columns: key w34/<word>/<Person_0xx_sample_NN> or wlpsl/<word>/<n>; source w34 / wlpsl; signer w34_Person_0xx or
wlpsl; lemma = gloss = the output token of d_words.csv ('' for a WLPSL word left out); group w34:<word> /
wlpsl:<word>; flags w34_test_signer or w34_training_signer (W34), wlpsl_test_only (WLPSL), plus the cut rule's flags.
Writes kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz, <name>_manifest.csv (one line per source file: key,
source, word, signer, split, token, sha256, frames, sign_start, sign_end, segment_ok) and <name>.sha256.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml.psl_sent.b_data import sha256_file  # noqa: E402
from rumooz_ml.psl_sent.b_io import SourceReader  # noqa: E402
from rumooz_ml.psl_sent.b_packing import StreamingPackWriter, resample_raw_25, to25  # noqa: E402
from rumooz_ml.psl_sent.b_reps import _sub_cut  # noqa: E402
from rumooz_ml.psl_sent.d_data import (D_SIGNERS, D_WORDS, EXTRA_PACK, FLAG_TEST, FLAG_TRAIN, FLAG_WLPSL,  # noqa: E402
                                       SRC_W34, SRC_WLPSL, person_of_file, read_signers, read_words, signer_id,
                                       w34_key, w34_token_of, wlpsl_key, wlpsl_token_of)

W34_DIR = r"D:\tools\rumooz_night\words34\points"
WLPSL_DIR = "data/landmarks/tasks_full/wlpsl"
N_WLPSL = 248


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w34", default=W34_DIR)
    ap.add_argument("--wlpsl", default=str(ROOT / WLPSL_DIR))
    ap.add_argument("--words", default=str(ROOT / D_WORDS))
    ap.add_argument("--signers", default=str(ROOT / D_SIGNERS))
    ap.add_argument("--out", default=str(ROOT / EXTRA_PACK))
    ap.add_argument("--n-wlpsl", type=int, default=N_WLPSL, help="refuse unless exactly this many WLPSL files exist")
    ap.add_argument("--limit", type=int, default=0, help="only the first N files of each set (a check)")
    a = ap.parse_args(argv)
    C = _load(HERE / "psl_data_common.py", "psl_data_common_for_d")
    b_pack = _load(HERE / "b_pack.py", "b_pack_for_d")
    words = read_words(a.words)
    sp = read_signers(a.signers)
    test, train = set(sp["test"]), set(sp["training"])
    tok34, tokwl = w34_token_of(words), wlpsl_token_of(words)
    wl_words = {r["word"] for r in words if r["source_set"] == SRC_WLPSL}
    w34_files = sorted(Path(a.w34).glob("*/*.npz"))
    wl_files = sorted(Path(a.wlpsl).glob("*/*.npz"), key=lambda p: (p.parent.name, int(p.stem) if p.stem.isdigit() else 0, p.stem))
    if len(wl_files) != a.n_wlpsl and not a.limit:
        print(f"REFUSED: {len(wl_files)} WLPSL point files under {a.wlpsl}, expected {a.n_wlpsl}")
        return 2
    odd = sorted({p.parent.name for p in wl_files} - wl_words) + sorted({p.parent.name for p in w34_files} - set(tok34))
    if odd:
        print(f"REFUSED: folders not in d_words.csv: {odd}")
        return 2
    if a.limit:
        w34_files, wl_files = w34_files[:a.limit], wl_files[:a.limit]
    out = Path(a.out)
    w = StreamingPackWriter(out, out.with_name(out.stem + "_work"))
    man = []
    with SourceReader(None) as reader:
        for i, p in enumerate([(SRC_W34, f) for f in w34_files] + [(SRC_WLPSL, f) for f in wl_files]):
            src, f = p
            word = f.parent.name
            pts = reader.load(str(f.resolve()))
            fps = float(pts.meta.get("fps") or 0.0)
            if fps <= 0:
                raise SystemExit(f"{f}: no frame rate in the file's meta")
            wd, ht = float(pts.meta.get("width") or 1), float(pts.meta.get("height") or 1)
            t = pts.n_frames
            s0, s1, flags = _sub_cut(pts.xy75, 0, t - 1, fps, wd, ht, C.segment_sign, repeats=True)
            if src == SRC_W34:
                person = person_of_file(f.name)
                if person in test:
                    split, sg = FLAG_TEST, signer_id(person)
                elif person in train:
                    split, sg = FLAG_TRAIN, signer_id(person)
                else:
                    raise SystemExit(f"{f}: person {person} is in neither list of d_signers.json")
                key, token = w34_key(word, f.stem), tok34[word]
            else:
                split, sg = FLAG_WLPSL, "wlpsl"
                key, token = wlpsl_key(word, f.stem), tokwl.get(word, "")
            flags = [split] + flags
            ok = b_pack.segment_ok_of(";".join(flags))
            xy, vis, t25, src_t = resample_raw_25(pts.xy75, pts.vis, pts.t_ms, fps)
            n25 = len(xy)
            a25, e25 = to25(src_t, s0, n25), to25(src_t, s1, n25)
            w.add(xy, vis, t25, key=key, signer=sg, gloss=token, src_path=f.resolve().as_posix(), fps=25.0,
                  width=int(wd), height=int(ht), sign_start=a25, sign_end=max(a25, e25), segment_ok=ok, source=src,
                  label="", lemma=token, group=f"{src}:{word}", repetition=0, flags=";".join(dict.fromkeys(flags)),
                  file_start=0, file_end=t - 1, src_sha256=pts.sha256)
            man.append([key, src, word, sg, split, token, pts.sha256, t, n25, s0, s1, int(ok)])
            if (i + 1) % 500 == 0:
                print(f"  {i + 1} files", flush=True)
    info = w.close({"stage": "D", "kind": "extra pack (W34 + WLPSL)", "index_sha256": "",
                    "words_sha256": sha256_file(a.words), "signers_sha256": sha256_file(a.signers),
                    "w34_dir": str(a.w34), "wlpsl_dir": str(a.wlpsl), "n_w34": len(w34_files), "n_wlpsl": len(wl_files),
                    "limit": a.limit, "cut_rule": "b_reps._sub_cut(segment_sign, repeats=True) on the whole file"})
    mpath = out.with_name(out.stem + "_manifest.csv")
    with open(mpath, "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["key", "source", "word", "signer", "split", "token", "sha256", "frames_file", "frames_25fps",
                     "sign_start_file", "sign_end_file", "segment_ok"])
        wr.writerows(man)
    digest = sha256_file(out)
    out.with_name(out.name + ".sha256").write_text(f"{digest}  {out.name}\n", encoding="utf-8")
    n_ok = sum(r[-1] for r in man)
    print(f"packed {info['n_clips']} clips ({len(w34_files)} W34, {len(wl_files)} WLPSL), {info['n_frames']} frames at "
          f"25 fps, {out.stat().st_size / 1e6:.1f} MB, sign cut decided for {n_ok}; sha256 {digest}; manifest {mpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
