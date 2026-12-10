r"""ONE run of stage H, part 3 (PSL_SENTENCE_PLAN.md, Addendum 70): stage D's sentence model, arm D1, with the three
old HFAD people held out by person and clips of the new HFAD pack added. Nothing else differs from d_train_run.py.

    python -I scripts/psl_sent/h3_train_run.py --h-pack <psl_sent_h_points_v1.npz> --h3-arm w1|w5|w5s5|w5s10 \
        --arm D1 --steps 55316 --name H3_<arm>_HFAD3_55316 --out <runs>/<name> [every other option of d_train_run.py]

How: d_train_run is imported and two of its names are replaced for this process (its file is not edited):
  forbidden_for_run   the stage-B list as always, plus every single-word clip of hfad_m1, person205 and person255
                      (h3_data.held_word_keys): they leave the word pools and the pack's guard refuses them.
  DComposer           a function that first checks that no clip of a held-out person is among the word clips, then
                      adds the new pack's clips (read through a guard that refuses every other clip of that pack):
                      single-word clips of the arm's people into the word pools (clips_by_lemma, with their tight
                      cuts), and for the arms with sentences their clips of the labelled HFAD sentences as real
                      training sentences (real_clips / real_labels, numbers 9001..). The labels of ALL ten HFAD
                      sentences are given, so a sentence the arm does not train is a held-out label (never a run
                      of a joined real example). Then the real DComposer is built with these.
Tests are those of d_train_run.py unchanged; test 4 is the 30 labelled HFAD sentence clips of the held-out people.
After a finished run h3_run.json is written beside its outputs.
Exit codes: those of d_train_run.py.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import d_train_run as DT  # noqa: E402
from rumooz_ml.psl_sent import h3_data as H3  # noqa: E402
from rumooz_ml.psl_sent import h_data as H  # noqa: E402
from rumooz_ml.psl_sent.b_data import BGuard, ForbiddenClipError, RefusedError  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.tight import tight_cut_raw  # noqa: E402

STATE: dict = {}


def h_columns(path: str) -> tuple[list[str], list[str]]:
    with np.load(path, allow_pickle=False) as z:
        keys = [str(k) for k in z["key"]]
        lemmas = [str(x) for x in z["lemma"]]
        src = {str(s) for s in z["source"]}
    if src != {H.SRC_H} or any(not k.startswith(H.KEY_PREFIX) for k in keys):
        raise RefusedError(f"{path} is not a stage-H pack (sources {sorted(src)})")
    if len(set(keys)) != len(keys):
        raise RefusedError(f"{path} has a key twice")
    old = [k for k in keys if H.split_key(k)[:2] in H.OLD_FRONT]
    if old:
        raise RefusedError(f"{path} holds {len(old)} clips of {H.OLD_FRONT}, which the stage-B pack already has")
    return keys, lemmas


def patch(h_pack: str, arm: str) -> None:
    people, which = H3.ARMS[arm]
    orig_forbidden, orig_composer = DT.forbidden_for_run, DT.DComposer
    keys, lemmas = h_columns(h_pack)
    STATE.update(h_pack=str(h_pack), arm=arm, people=list(people), sentences=which, held_people=list(H3.HELD),
                 pack_clips=len(keys))

    def forbidden_for_run(cols, b_arm, rset, sets, t2, t5):
        why = orig_forbidden(cols, b_arm, rset, sets, t2, t5)
        held = H3.held_word_keys(cols)
        clash = set(held) & set(why)
        if clash:
            raise ForbiddenClipError(f"{len(clash)} held-out HFAD word clips were forbidden already, e.g. "
                                     f"{sorted(clash)[0]}: the lists changed")
        STATE["b_cols"] = {k: cols[k] for k in ("key", "source", "signer", "lemma", "label")}
        STATE.update(b_held_word_clips=len(held), b_forbidden_before=len(why))
        return dict(why, **held)

    def composer(d_arm, clips_by_lemma, tight, sents, ban, tokens, max_len, seed, **kw):
        cols = STATE.pop("b_cols")
        held = set(H3.HELD)
        leaked = [c.key for cl in clips_by_lemma.values() for c in cl if c.signer in held]
        leaked += [c.key for cl in kw["real_clips"].values() for c in cl if c.signer in held]
        if leaked:
            raise ForbiddenClipError(f"{len(leaked)} clips of held-out people reached the training clips, e.g. {leaked[0]}")
        gl = H3.gloss_lemmas(cols)
        labels = H3.sentence_labels(cols)
        nos = H3.sentence_numbers(labels)
        trained = H3.trained_sentences(labels, which)
        w_rows = H3.word_rows(keys, lemmas, gl, people)
        s_rows = H3.sentence_rows(keys, labels, trained, people) if trained else []
        forb = H3.forbidden(keys, w_rows + s_rows)
        tok = set(tokens)
        miss = sorted({r["lemma"] for r in w_rows if r["lemma"] not in tok} |
                      {t for lab in labels.values() for t in lab if t not in tok})
        if miss:
            raise RefusedError(f"stage-H3 words outside the sign list: {miss[:5]}")
        t0 = time.time()
        pack = PointsPack(h_pack, guard=BGuard(forb, forb))
        clips = {k: list(v) for k, v in clips_by_lemma.items()}
        tight = dict(tight)
        before = {k: len(v) for k, v in clips.items()}
        for r in w_rows:
            raw = pack.raw(r["key"])
            c = prepare(raw)
            if c.signer != r["person"]:
                raise RefusedError(f"{r['key']}: signer {c.signer!r} in the pack, {r['person']!r} in its key")
            tc = tight_cut_raw(raw)
            tight[r["key"]] = None if tc.fallback else (c.prepared.to25(tc.start), c.prepared.to25(tc.end))
            clips.setdefault(r["lemma"], []).append(c)
        real_clips = {int(k): list(v) for k, v in kw["real_clips"].items()}
        real_labels = {int(k): tuple(v) for k, v in kw["real_labels"].items()}
        if set(nos.values()) & (set(real_clips) | set(real_labels)):
            raise RefusedError("the HFAD sentence numbers are taken already")
        for g, no in nos.items():
            real_labels[no] = tuple(labels[g])
        for r in s_rows:
            c = prepare(pack.raw(r["key"]))
            if c.signer != r["person"]:
                raise RefusedError(f"{r['key']}: signer {c.signer!r} in the pack, {r['person']!r} in its key")
            real_clips.setdefault(r["no"], []).append(c)
        del pack
        gc.collect()
        whole = set(kw.get("whole_video_keys", ()))
        usable = {k for k, v in clips.items() if any(c.key not in whole for c in v)}
        short = sum(1 for s in sents if any(t not in usable for t in s))
        if short:
            raise RefusedError(f"{short} written sentences hold a word without a clip usable in a sentence")
        STATE.update(
            h_word_clips=len(w_rows), h_word_clips_by_person=dict(sorted(Counter(r["person"] for r in w_rows).items())),
            h_words=len({r["lemma"] for r in w_rows}), h_forbidden=len(forb),
            words_without_clip_before=len({r["lemma"] for r in w_rows if r["lemma"] not in before}),
            h_sentence_clips=len(s_rows), h_sentences_trained={g: nos[g] for g in trained},
            h_sentences_not_trained=sorted(g for g in labels if g not in trained),
            h_sentence_clips_by_person=dict(sorted(Counter(r["person"] for r in s_rows).items())),
            sentence_labels={g: list(labels[g]) for g in sorted(labels)},
            real_sentences_in_training=len([n for n, v in real_clips.items() if v]),
            single_sign_clips_after=sum(len(v) for v in clips.values()), lemmas_with_clips_after=len(clips),
            h_seconds=round(time.time() - t0, 1))
        print("stage H3:", json.dumps({k: v for k, v in STATE.items() if k not in ("h_pack", "sentence_labels")}),
              flush=True)
        # the composer's own checks also know the new pack's refused clips
        kw = dict(kw, real_clips=real_clips, real_labels=real_labels, forbidden_keys=dict(kw["forbidden_keys"], **forb))
        return orig_composer(d_arm, clips, tight, sents, ban, tokens, max_len, seed, **kw)

    DT.forbidden_for_run, DT.DComposer = forbidden_for_run, composer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--h-pack", required=True)
    ap.add_argument("--h3-arm", required=True, choices=list(H3.ARMS))
    h, rest = ap.parse_known_args(argv)
    if "--arm" not in rest or rest[rest.index("--arm") + 1] != "D1":
        print("REFUSED: a stage-H3 run is --arm D1")
        return 2
    if "--out" not in rest:
        print("REFUSED: --out missing")
        return 2
    out = Path(rest[rest.index("--out") + 1])
    if not Path(h.h_pack).exists():
        print(f"REFUSED: {h.h_pack} missing")
        return 2
    already = (out / "done.json").exists()
    try:
        patch(h.h_pack, h.h3_arm)
    except (RefusedError, ValueError) as e:
        print(f"REFUSED: {e}")
        return 2
    rc = DT.main(rest)
    # d_train_run's own settings.json counts the clips BEFORE this file adds any, and its inputs.json does not know
    # the stage-H files: h3_run.json is the record of what was added. Written for a failed run too.
    if not already and out.is_dir():
        files = [ROOT / "rumooz_ml/psl_sent/h_data.py", ROOT / "rumooz_ml/psl_sent/h3_data.py", HERE / "h3_train_run.py"]
        doc = dict({k: v for k, v in STATE.items() if k != "b_cols"}, stage="H3", plan=H3.PLAN, exit_code=rc,
                   h_pack_sha256=DT.sha256(Path(h.h_pack)),
                   code={str(p.relative_to(ROOT)).replace("\\", "/"): DT.sha256(p) for p in files})
        (out / "h3_run.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
