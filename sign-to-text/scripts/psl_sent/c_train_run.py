r"""ONE stage-C run (PSL_SENTENCE_PLAN.md, Addendum 12): arm C1 (real-word mixing), or B1 / B0 as in stage B, on a
held-out set R1 / R2 / R3 or on set ALL (nothing held out), with test 6 in the decoding.

    python -I scripts/psl_sent/c_train_run.py --arm C1 --set R1 --seed 0 --steps 13829 --batch 32 --max-len 600 \
        --points <psl_sent_b_points_v1.npz> --pool-dir configs/psl_sent/c_pools --n-sentences 500000 \
        --out <runs>/C1_R1_seed0
    python -I scripts/psl_sent/c_train_run.py --arm C1 --set ALL --seed 0 --steps 27658 ... --out <runs>/C1_ALL_seed0

Same training loop, model, loss, data checks and exit codes as scripts/psl_sent/b_train_run.py (its functions are
imported; that file is not changed). Differences:
  - arm C1: rumooz_ml/psl_sent/c_compose.CComposer, word pieces from --pieces (default
    data/manifests/psl_c_pieces.csv, ok rows of the run's real training clips only);
  - set ALL: no held-out sentence, all 14 sentences trained on minus the test-2 clips (derived in code, the list
    files are not changed); test 1 is empty;
  - decoding adds 'test6' (c_compose.build_test6: 300 sequences of 2 to 5 real word pieces of the run's test-2
    clips) for every arm;
  - refuses (exit 2, nothing written) when the pieces file is missing, names a clip that is not in the pack or not
    of its sentence, has a frame count other than the prepared clip's, or a usable row outside its clip.
settings.json / inputs.json also record the pieces file (SHA-256), the per-word training piece counts and how many
pool sentences contain a piece word. No timing mode here (N comes from stage B).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import b_train_run as B  # noqa: E402
from b_train_run import (ExampleSet, TechnicalFailure, _failed, collate, new_model, pick_device, sha256,  # noqa: E402
                         train)
from rumooz_ml.psl_sent.b_compose import BComposer  # noqa: E402
from rumooz_ml.psl_sent.b_data import (B_FOLDS, F_SETS, F_TEST2, F_TEST5, WHOLE_VIDEO_FLAGS, BannedRunError,  # noqa: E402
                                       BanRuns, BGuard, ForbiddenClipError, RefusedError, banned_runs,
                                       check_run_inputs, forbidden_for_run, load_vocab_tokens, make_ban, pack_columns,
                                       read_cslr, read_folds)
from rumooz_ml.psl_sent.c_compose import (ALL, PIECES, CComposer, build_test6, check_piece_rows,  # noqa: E402
                                          ok_pieces, piece_summary, prepared_lengths, read_piece_rows, sets_with_all,
                                          run_test2_keys)
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.model import greedy_decode, n_params  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.tight import tight_cut_raw  # noqa: E402

ARMS = ("B0", "B1", "C1")
SETS_C = ("R1", "R2", "R3", ALL)


def code_hashes() -> dict:
    h = B.code_hashes()
    for p in (Path(__file__).resolve(), HERE / "b_train_run.py"):
        h[str(p.relative_to(ROOT)).replace("\\", "/")] = sha256(p)
    return h


def read_lists(a):
    """(sets with ALL added, test 2, test 5). RefusedError when a list is missing."""
    missing = [n for n in (F_SETS, F_TEST2, F_TEST5) if not (Path(a.folds_dir) / n).exists()]
    if missing:
        raise RefusedError(f"list(s) missing in {a.folds_dir}: {missing}; run b_make_test_lists.py first")
    sets, t2, t5 = read_folds(a.folds_dir)
    labels = {n: s.tokens for n, s in read_cslr(ROOT).items()}
    return sets_with_all(sets, labels), t2, t5


def load_pieces(a, cols) -> tuple[list, list, dict]:
    """(all rows, ok pieces, info). RefusedError when the file is missing or does not fit the pack."""
    p = Path(a.pieces)
    if not p.exists():
        raise RefusedError(f"pieces file {p} missing")
    rows = read_piece_rows(p)
    labels = {n: s.tokens for n, s in read_cslr(ROOT).items()}
    groups = {str(k): str(g) for k, g in zip(cols["key"], cols["group"])}
    bad = check_piece_rows(rows, prepared_lengths(a.points), groups, labels)
    if bad:
        raise RefusedError(f"{len(bad)} problem(s) in the pieces file, e.g. " + "; ".join(bad[:3]))
    ok = ok_pieces(rows)
    info = {"file": p.name, "sha256": sha256(p), "rows": len(rows), "ok_rows": len(ok),
            "ok_clips": len({x.clip_id for x in ok})}
    return rows, ok, info


def build(a, arm: str, rset: str | None, seed: int):
    """Guarded training data -> (composer, tokens, info). As b_train_run.build, plus arm C1 and set ALL."""
    from b_sentence_pool import pool_path, read_pool
    cs = read_cslr(ROOT)
    sets, t2, t5 = read_lists(a)
    tokens = load_vocab_tokens(ROOT, a.vocab)
    cols = pack_columns(a.points)
    problems = check_run_inputs(a.points, a.vocab, cols, sets, t2, t5)
    pp = pool_path(a.pool_dir, seed)
    pool = None
    if not pp.exists():
        problems.append(f"sentence pool {pp} missing: run b_sentence_pool.py")
    else:
        pool = read_pool(pp)
        if pool.get("vocab_sha256") != sha256(Path(a.vocab)) or pool.get("pack_sha256") != sha256(Path(a.points)):
            problems.append(f"sentence pool {pp.name} was made for another vocabulary or pack: run b_sentence_pool.py")
    if problems:
        raise RefusedError("; ".join(problems))
    _, ok, pinfo = load_pieces(a, cols)                     # every arm: test 6 needs the pieces too
    real_arm = arm in ("B1", "C1")
    # C1 must never load more than B1 does: the same forbidden list (b_data, unchanged)
    why = forbidden_for_run(cols, "B1" if real_arm else "B0", rset if real_arm else None, sets, t2, t5)
    guard = BGuard(why, why)
    pack = PointsPack(a.points, guard=guard)
    tok = set(tokens)
    clips_by_lemma, tight, n_tight = {}, {}, 0
    real_clips: dict[int, list] = {}
    train_sents = set(sets["sets"][rset]["training"]) if real_arm else set()
    whole = set()
    for k, s, lem, g, fl in zip(cols["key"], cols["source"], cols["lemma"], cols["group"], cols["flags"]):
        k, s, lem, g = str(k), str(s), str(lem), str(g)
        if k in why:
            continue
        if s in ("dict", "hfad") and lem in tok:
            raw = pack.raw(k)
            c = prepare(raw)
            tc = tight_cut_raw(raw)
            tight[k] = None if tc.fallback else (c.prepared.to25(tc.start), c.prepared.to25(tc.end))
            n_tight += tight[k] is not None
            clips_by_lemma.setdefault(lem, []).append(c)
            if {f.split(":")[0] for f in str(fl).split(";") if f} & set(WHOLE_VIDEO_FLAGS):
                whole.add(k)
        elif s == "cslr" and real_arm:
            no = int(g.split(":")[1])
            if no in train_sents:
                real_clips.setdefault(no, []).append(prepare(pack.raw(k)))
    ban = make_ban(ROOT)
    labels = {n: cs[n].tokens for n in cs}
    for n in real_clips:
        miss = [t for t in labels[n] if t not in tok]
        if miss:
            raise RefusedError(f"label of sentence {n} has tokens outside the vocabulary: {miss}")
    sents = [tuple(s) for s in pool["sentences"]][: a.n_sentences]
    pool_info = {"file": pp.name, "sha256": sha256(pp), "sentences": len(sents), "built_in_seconds": pool.get("seconds"),
                 "counts": pool.get("counts")}
    common = dict(whole_video_keys=whole)
    if arm == "C1":
        real_keys = {c.key for cl in real_clips.values() for c in cl}
        train_pieces = [p for p in ok if p.clip_id in real_keys]
        comp = CComposer(clips_by_lemma, tight, sents, ban, tokens, a.max_len, seed, real_clips=real_clips,
                         real_labels=labels, pieces=train_pieces, forbidden_keys=why, **common)
        counts = comp.piece_counts()
        pinfo.update({"training_clips_with_pieces": len({p.clip_id for p in train_pieces}),
                      "training_pieces": len(train_pieces), "per_word": counts, "summary": piece_summary(counts),
                      "pool_sentences_with_a_piece_word": int(len(comp.mix_index)) if comp.mix_has_piece_word else 0})
    else:
        comp = BComposer(arm, clips_by_lemma, tight, sents, ban, tokens, a.max_len, seed,
                         real_clips=real_clips or None, real_labels=labels if arm == "B1" else None, **common)
    info = {"single_sign_clips": sum(len(v) for v in clips_by_lemma.values()), "lemmas_with_clips": len(clips_by_lemma),
            "whole_video_clips_single_only": len(whole), "tight_cuts": n_tight,
            "real_training_clips": {str(k): len(v) for k, v in sorted(real_clips.items())},
            "forbidden_clips": len(why), "sentence_pool": pool_info, "pieces": pinfo}
    print("training data:", json.dumps(info), flush=True)
    return comp, tokens, info


# ------------------------------------------------------------------ test 6 and decoding (unguarded pack, after training)
def test6_items(points: str, pieces_path: str, sets: dict, test2: dict, rset: str | None, pack=None) -> list[dict]:
    """Test 6 of a run on set rset (None = arm B0: all test-2 clips): c_compose.build_test6 on the ok pieces of
    the run's test-2 clips. Deterministic (seed 20261203)."""
    ok = ok_pieces(read_piece_rows(pieces_path))
    t2keys = run_test2_keys(sets, test2, rset)
    use = [p for p in ok if p.clip_id in t2keys]
    pack = pack or PointsPack(points)
    clips = {k: prepare(pack.raw(k)) for k in sorted({p.clip_id for p in use})}
    return build_test6(use, clips, BanRuns(banned_runs(read_cslr(ROOT))))


@torch.no_grad()
def run_model(model, feats, tokens, device):
    x = torch.from_numpy(feats)[None].to(device)
    logits, ol = model(x, torch.tensor([len(feats)], device=device))
    return [tokens[i - 1] for i in greedy_decode(logits, ol)[0]]


@torch.no_grad()
def decode(model, a, arm, rset, tokens, device):
    cs = read_cslr(ROOT)
    sets, t2, t5 = read_lists(a)
    cols = pack_columns(a.points)
    pack = PointsPack(a.points)
    meta = {str(k): (str(s), str(g), str(lab)) for k, s, g, lab in
            zip(cols["key"], cols["source"], cols["group"], cols["label"])}
    model.eval()
    real_arm = arm in ("B1", "C1")
    held = set(sets["sets"][rset]["held_out"]) if real_arm else set()
    t2ids = run_test2_keys(sets, t2, rset if real_arm else None)
    todo = []
    for k, (s, g, lab) in meta.items():
        if s == "cslr":
            no = int(g.split(":")[1])
            if not real_arm:
                todo.append(("cslr", k, no))
            elif no in held:
                todo.append(("test1", k, no))
            elif k in t2ids:
                todo.append(("test2", k, no))
        elif s == "fesf":
            todo.append(("test3", k, None))
        elif s == "hfad_sentence" and lab:
            todo.append(("test4", k, None))
    for it in t5["items"]:
        todo.append(("test5", it["clip_id"], None))
    t5lemma = {it["clip_id"]: it["lemma"] for it in t5["items"]}
    rows = []
    for test, k, no in todo:
        s, g, lab = meta[k]
        feats = to_features(prepare(pack.raw(k)).seq)
        hyp = run_model(model, feats, tokens, device)
        ref = list(cs[no].tokens) if no is not None else (json.loads(lab) if lab else
                                                          [t5lemma[k]] if test == "test5" else None)
        rows.append({"test": test, "id": k, "sentence": no, "group": g, "ref": ref, "hyp": hyp, "n_frames": len(feats)})
    for it in test6_items(a.points, a.pieces, sets, t2, rset if real_arm else None, pack=pack):
        feats = to_features(it["seq"])
        rows.append({"test": "test6", "id": it["id"], "sentence": None, "group": None, "ref": it["ref"],
                     "hyp": run_model(model, feats, tokens, device), "n_frames": len(feats)})
    return rows


# ------------------------------------------------------------------ the run
def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    read_lists(a)                                           # refuses before anything is written
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in B.OWN_FILES]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    t_start = time.time()
    device = pick_device(a.device)
    torch.manual_seed(a.seed)
    comp, tokens, info = build(a, a.arm, a.set, a.seed)
    out.mkdir(parents=True)
    model = new_model(a, len(tokens)).to(device)
    loader = torch.utils.data.DataLoader(ExampleSet(comp, a.steps * a.batch), batch_size=a.batch, shuffle=False,
                                         num_workers=a.workers, collate_fn=collate, drop_last=True)
    curve, stats = [], {"redrawn_too_long": 0, "kinds": {}}
    d = train(model, loader, a.steps, device, a.amp, curve, stats, a.log_every)
    if d != a.steps:
        raise TechnicalFailure(f"training stopped after {d} of {a.steps} steps")
    t_train = time.time() - t_start
    del loader, comp
    kw = {"d_model": 32, "n_layers": 2, "n_heads": 2, "ff": 64} if a.smoke_model else {}
    settings = {"stage": "C", "arm": a.arm, "set": a.set, "seed": a.seed, "steps": a.steps, "batch": a.batch,
                "max_len": a.max_len, "amp": a.amp, "workers": a.workers, "smoke_model": bool(a.smoke_model),
                "n_sentences": a.n_sentences, "lr": B.LR, "weight_decay": B.WEIGHT_DECAY,
                "warmup_frac": B.WARMUP_FRAC, "grad_clip": B.GRAD_CLIP, "device": str(device),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
                "n_tokens": len(tokens), "data": info, "example_kinds": stats["kinds"],
                "redrawn_too_long": stats["redrawn_too_long"], "train_seconds": round(t_train, 1)}
    # the model is saved straight after training, BEFORE decoding (a crash while decoding keeps it)
    torch.save({"state_dict": model.state_dict(), "tokens": tokens, "settings": settings,
                "model_kwargs": {"n_signs": len(tokens), **kw}}, out / "model.pt")
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for st, lo, lr in curve:
            f.write(f"{st},{lo:.6f},{lr:.6e}\n")
    rows = decode(model, a, a.arm, a.set, tokens, device)
    with open(out / "decoded.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    settings["n_decoded"] = len(rows)
    settings["decoded_per_test"] = {t: sum(1 for r in rows if r["test"] == t) for t in sorted({r["test"] for r in rows})}
    settings["total_seconds"] = round(time.time() - t_start, 1)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    fd = Path(a.folds_dir)
    inputs = {"points": {"path": str(a.points), "sha256": sha256(Path(a.points))},
              "vocab": {"path": str(a.vocab), "sha256": sha256(Path(a.vocab))},
              "lists": {n: sha256(fd / n) for n in (F_SETS, F_TEST2, F_TEST5)},
              "sentence_pool": {"file": info["sentence_pool"]["file"], "sha256": info["sentence_pool"]["sha256"]},
              "pieces": {"path": str(a.pieces), "sha256": info["pieces"]["sha256"]},
              "labels": {p: sha256(ROOT / p) for p in ("configs/psl_sent/cslr_glosses.csv",
                                                      "data/manifests/psl_word_table.csv")},
              "code": code_hashes()}
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                   encoding="utf-8")
    print(f"done {out} in {time.time() - t_start:.0f} s; decoded {settings['decoded_per_test']}; "
          f"example kinds {stats['kinds']}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--set", choices=list(SETS_C), default=None, help="held-out set, or ALL (B1 and C1 only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="refused unless --force-amp (the plan runs without AMP)")
    ap.add_argument("--force-amp", action="store_true")
    ap.add_argument("--points", default=str(ROOT / B.PACK))
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--folds-dir", default=str(ROOT / B_FOLDS))
    ap.add_argument("--pool-dir", default=str(ROOT / "configs/psl_sent/b_pools"),
                    help="sentence pools (b_pool_seed<k>.json.gz); stage C uses configs/psl_sent/c_pools")
    ap.add_argument("--n-sentences", type=int, default=100_000, help="written sentences used from the pool file")
    ap.add_argument("--pieces", default=str(ROOT / PIECES), help="word pieces of the real clips (c_transfer.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--smoke-model", action="store_true", help="LOCAL TESTS / REHEARSAL ONLY: 2 layers of width 32")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.amp and not a.force_amp:
        print("REFUSED: --amp (the plan runs in float32; add --force-amp to override)", flush=True)
        return 2
    if a.amp and not (a.device.startswith("cuda") or (a.device == "auto" and torch.cuda.is_available())):
        a.amp = False
    if (a.arm == "B0") == (a.set is not None):
        ap.error("B1 and C1 need --set R1|R2|R3|ALL; B0 takes no --set")
    try:
        return run(a)
    except RefusedError as e:                                  # nothing is written: the inputs are not right
        print(f"REFUSED: {e}", flush=True)
        return 2
    except (ForbiddenClipError, BannedRunError) as e:
        _failed(a.out, e, True)
        print(f"GUARD STOPPED THE RUN: {e!r}", flush=True)
        return 4
    except Exception as e:  # noqa: BLE001
        _failed(a.out, e, False)
        print(f"TECHNICAL FAILURE: {e!r}", flush=True)
        return 3


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
