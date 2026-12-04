r"""ONE stage-D run (PSL_SENTENCE_PLAN.md, Addendum 15): arm D0 (C1 + many signers) or D1 (D0 + strong variation)
on set ALL, with tests 2 to 6 as stage C decodes them for set ALL, plus tests 7, 8 and 9 (D.6).

    python -I scripts/psl_sent/d_train_run.py --arm D1 --set ALL --seed 0 --steps 110632 --name D1_ALL_seed0_8N \
        --batch 32 --max-len 600 --points <psl_sent_b_points_v1.npz> --extra <psl_sent_d_extra_v1.npz> \
        --pool-dir configs/psl_sent/c_pools --d-pool-dir configs/psl_sent/d_pools --n-sentences 500000 \
        --out <runs>/D1_ALL_seed0_8N

Same training loop, model, loss, optimiser, schedule, data checks and exit codes as stage C (functions of
b_train_run.py / c_train_run.py are imported; those files are not changed). Differences:
  - composer rumooz_ml/psl_sent/d_compose.DComposer (D.4); the output layer is as wide as configs/psl_sent/
    d_vocab.json (the stage-C list with the w34: outputs appended); model.pt holds that sign list;
  - written sentences: FOUR lists for seed 0 (D.4: 4 x 500,000 = 2,000,000): the frozen stage-C list
    c_pools/b_pool_seed0.json.gz and d_pools/b_pool_seed{2,3,4}.json.gz (made by b_sentence_pool.py with writer
    seeds b-2, b-3, b-4). Each list must have been made for b_vocab.json and the frozen stage-B pack;
  - W34 clips of TRAINING signers from the extra pack (--extra), read through a guard that refuses every clip of a
    test signer and every WLPSL clip (d_data.extra_forbidden);
  - decoding: tests 2, 3, 4, 5, 6 exactly as c_train_run.decode does for arm C1 on set ALL, then
      test7  every W34 clip of the 8 test signers, the whole file as b_predict.py reads it (ref = the word's token)
      test8  every WLPSL clip whose word has exactly one entry (dropped, and said so, if any earlier stage is found
             to have trained on a WLPSL clip: d_data.wlpsl_findings)
      test9  d_compose.build_test9 (300 sequences of 2 to 4 outputs, one test signer each, seed 20261204)
Refuses (exit 2, nothing written) when d_vocab.json does not extend b_vocab.json, a list is missing or was made for
other files, the extra pack disagrees with d_words.csv / d_signers.json, or d_signers.json is not the D.3 split.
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
import c_train_run as CT  # noqa: E402
from b_train_run import ExampleSet, TechnicalFailure, _failed, collate, new_model, pick_device, sha256, train  # noqa: E402
from rumooz_ml.psl_sent.b_data import (B_FOLDS, F_SETS, F_TEST2, F_TEST5, WHOLE_VIDEO_FLAGS, BannedRunError,  # noqa: E402
                                       BanRuns, BGuard, ForbiddenClipError, RefusedError, banned_runs,
                                       check_run_inputs, forbidden_for_run, load_vocab_tokens, make_ban, pack_columns,
                                       read_cslr)
from rumooz_ml.psl_sent.c_compose import ALL, PIECES, piece_summary  # noqa: E402
from rumooz_ml.psl_sent.d_compose import D_ARMS, DComposer, build_test9  # noqa: E402
from rumooz_ml.psl_sent.d_data import (D_SIGNERS, D_VOCAB, D_WORDS, EXTRA_PACK, SRC_W34, SRC_WLPSL,  # noqa: E402
                                       check_d_vocab, check_extra_pack, extra_forbidden, extra_rows,
                                       read_signers, read_words, signer_id, split_signers, wlpsl_findings)
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.model import n_params  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.tight import tight_cut_raw  # noqa: E402

D_POOLS = "configs/psl_sent/d_pools"
# plan D.4: seed 0 reads the frozen stage-C list of seed 0 and three new lists (writer seeds b-2, b-3, b-4)
LISTS_FOR_SEED = {0: (("c", 0), ("d", 2), ("d", 3), ("d", 4))}
DIAG_EXAMPLES = 400


def code_hashes() -> dict:
    h = CT.code_hashes()
    for p in (Path(__file__).resolve(), HERE / "c_train_run.py", ROOT / "rumooz_ml/psl_sent/d_compose.py",
              ROOT / "rumooz_ml/psl_sent/d_data.py"):
        h[str(p.relative_to(ROOT)).replace("\\", "/")] = sha256(p)
    return h


def pool_files(a, seed: int) -> list[Path]:
    from b_sentence_pool import pool_path
    if seed not in LISTS_FOR_SEED:
        raise RefusedError(f"no sentence lists are planned for seed {seed} (plan D.4 names seed 0 only)")
    return [pool_path(a.pool_dir if d == "c" else a.d_pool_dir, s) for d, s in LISTS_FOR_SEED[seed]]


def load_sentence_lists(paths: list[Path], n_each: int, vocab: str, points: str) -> tuple[list, list, list]:
    """(sentences, per-list info, problems). Each list is read, checked, cut to n_each and its tokens interned
    (2 million sentences of shared strings), one list at a time."""
    from b_sentence_pool import read_pool
    vsha, psha = sha256(Path(vocab)), sha256(Path(points))
    sents, infos, problems = [], [], []
    for p in paths:
        if not p.exists():
            problems.append(f"sentence list {p} missing")
            continue
        pool = read_pool(p)
        if pool.get("vocab_sha256") != vsha or pool.get("pack_sha256") != psha:
            problems.append(f"sentence list {p.name} was made for another vocabulary or pack")
        got = pool["sentences"][:n_each]
        if len(got) < n_each:
            problems.append(f"sentence list {p.name} holds {len(got)} sentences, fewer than {n_each}")
        for s in got:
            sents.append(tuple(sys.intern(t) for t in s))
        infos.append({"file": f"{p.parent.name}/{p.name}", "sha256": sha256(p), "seed": pool.get("seed"),
                      "sentences": len(got), "counts": pool.get("counts"), "built_in_seconds": pool.get("seconds")})
        del pool, got
    return sents, infos, problems


def read_d_inputs(a) -> tuple[list, dict, list, list[dict], list[str]]:
    """(tokens, signers, words, extra-pack rows, problems)."""
    problems = []
    b_tokens = load_vocab_tokens(ROOT, a.vocab)
    d = json.loads(Path(a.d_vocab).read_text(encoding="utf-8"))
    tokens = list(d["tokens"])
    problems += check_d_vocab(tokens, b_tokens)
    if (d.get("stage_d") or {}).get("base_vocab_sha256") != sha256(Path(a.vocab)):
        problems.append("d_vocab.json was made from another b_vocab.json")
    for p in (a.words, a.signers, a.extra):
        if not Path(p).exists():
            problems.append(f"{p} missing")
    if problems:
        return tokens, {}, [], [], problems
    words = read_words(a.words)
    signers = read_signers(a.signers)
    persons = signers.get("clips_per_signer", {})
    again = split_signers(persons)
    if again["test"] != signers.get("test") or again["training"] != signers.get("training"):
        problems.append("d_signers.json is not the D.3 split of its own persons")
    if "Person_009" not in signers.get("training", []):
        problems.append("Person_009 is not a training signer")
    tok = set(tokens)
    miss = [r["token"] for r in words if r["token"] and r["token"] not in tok]
    if miss:
        problems.append(f"d_words.csv tokens outside d_vocab.json: {miss[:5]}")
    ecols = pack_columns(a.extra)
    info = ecols["info"]
    if info.get("words_sha256") != sha256(Path(a.words)) or info.get("signers_sha256") != sha256(Path(a.signers)):
        problems.append("the extra pack was made from another d_words.csv or d_signers.json")
    erows = extra_rows(ecols)
    problems += check_extra_pack(erows, signers, words)[:5]
    return tokens, signers, words, erows, problems


def wlpsl_check(a, erows: list[dict]) -> list[str]:
    """d_data.wlpsl_findings on the frozen stage-B pack (key, source, path, group, signer, source SHA-256), the
    lists and the pieces file."""
    with np.load(a.points, allow_pickle=False) as z:
        cols = {k: z[k] for k in ("key", "source", "src_path", "group", "signer", "src_sha256") if k in z.files}
    with np.load(a.extra, allow_pickle=False) as z:
        src, sh = z["source"], z["src_sha256"]
    wsha = {str(h) for s, h in zip(src, sh) if str(s) == SRC_WLPSL}
    fd = Path(a.folds_dir)
    files = [fd / n for n in (F_SETS, F_TEST2, F_TEST5)] + [Path(a.pieces), ROOT / "configs/psl_sent/c_reference_cuts.csv",
                                                           ROOT / "data/manifests/psl_b_clip_index.csv"]
    return wlpsl_findings(cols, wsha, files)


def build(a, arm: str, seed: int):
    """Guarded training data -> (composer, tokens, info). As c_train_run.build for C1 on ALL, plus W34."""
    cs = read_cslr(ROOT)
    sets, t2, t5 = CT.read_lists(a)
    tokens, signers, words, erows, problems = read_d_inputs(a)
    cols = pack_columns(a.points)
    problems += check_run_inputs(a.points, a.vocab, cols, sets, t2, t5)
    sents, list_info, pp = load_sentence_lists(pool_files(a, seed), a.n_sentences, a.vocab, a.points)
    problems += pp
    if problems:
        raise RefusedError("; ".join(problems))
    _, ok, pinfo = CT.load_pieces(a, cols)
    why = forbidden_for_run(cols, "B1", ALL, sets, t2, t5)
    pack = PointsPack(a.points, guard=BGuard(why, why))
    tok = set(tokens)
    clips_by_lemma, tight, n_tight, real_clips, whole = {}, {}, 0, {}, set()
    train_sents = set(sets["sets"][ALL]["training"])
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
        elif s == "cslr":
            no = int(g.split(":")[1])
            if no in train_sents:
                real_clips.setdefault(no, []).append(prepare(pack.raw(k)))
    # W34 clips of training signers, through a guard that refuses test-signer and WLPSL clips
    ewhy = extra_forbidden(erows, signers)
    epack = PointsPack(a.extra, guard=BGuard(ewhy, ewhy))
    w34_clips, w34_tight, n34 = {}, {}, 0
    for r in erows:
        if r["source"] != SRC_W34 or r["key"] in ewhy:
            continue
        raw = epack.raw(r["key"])
        c = prepare(raw)
        tc = tight_cut_raw(raw)
        w34_tight[r["key"]] = None if tc.fallback else (c.prepared.to25(tc.start), c.prepared.to25(tc.end))
        w34_clips.setdefault(r["lemma"], {}).setdefault(r["signer"], []).append(c)
        n34 += 1
    if any(k.startswith("wlpsl/") for k in w34_tight):
        raise ForbiddenClipError("a WLPSL clip reached the training clips")
    ban = make_ban(ROOT)
    labels = {n: cs[n].tokens for n in cs}
    for n in real_clips:
        miss = [t for t in labels[n] if t not in tok]
        if miss:
            raise RefusedError(f"label of sentence {n} has tokens outside the vocabulary: {miss}")
    real_keys = {c.key for cl in real_clips.values() for c in cl}
    train_pieces = [p for p in ok if p.clip_id in real_keys]
    comp = DComposer(arm, clips_by_lemma, tight, sents, ban, tokens, a.max_len, seed, real_clips=real_clips,
                     real_labels=labels, pieces=train_pieces, forbidden_keys=why, w34_clips=w34_clips,
                     w34_tight=w34_tight, test_signers={signer_id(p) for p in signers["test"]}, w34_forbidden=ewhy,
                     whole_video_keys=whole)
    counts = comp.piece_counts()
    pinfo.update({"training_clips_with_pieces": len({p.clip_id for p in train_pieces}),
                  "training_pieces": len(train_pieces), "per_word": counts, "summary": piece_summary(counts),
                  "pool_sentences_with_a_piece_word": int(len(comp.mix_index)) if comp.mix_has_piece_word else 0})
    wl = wlpsl_check(a, erows)
    info = {"single_sign_clips": sum(len(v) for v in clips_by_lemma.values()), "lemmas_with_clips": len(clips_by_lemma),
            "whole_video_clips_single_only": len(whole), "tight_cuts": n_tight,
            "real_training_clips": {str(k): len(v) for k, v in sorted(real_clips.items())},
            "forbidden_clips": len(why), "sentence_lists": list_info, "sentences_total": len(sents),
            "pieces": pinfo, "w34": dict(comp.w34_summary(), training_clips_loaded=n34,
                                         tight_cuts=sum(v is not None for v in w34_tight.values()),
                                         extra_pack_forbidden=len(ewhy)),
            "test_signers": signers["test"], "wlpsl_findings": wl}
    print("training data:", json.dumps({k: v for k, v in info.items() if k != "pieces"}), flush=True)
    return comp, tokens, info


def diagnostics(comp: DComposer, n: int) -> dict:
    """Kinds, share varied strongly and share of W34 clips over the first n example numbers (main process)."""
    comp.usage = {"dict": 0, "dict_w34_word": 0, "w34": 0, "w34_forced": 0}
    kinds = {}
    for i in range(n):
        _, _, kind, _ = comp.example_counted(i, 0)
        kinds[kind] = kinds.get(kind, 0) + 1
    u = dict(comp.usage)
    w = u["dict_w34_word"] + u["w34"]
    every = u["dict"] + w + u["w34_forced"]
    return {"examples": n, "kinds": dict(sorted(kinds.items())), "clip_choices": u,
            "w34_share_for_tokens_with_w34_and_dictionary_clips": (u["w34"] / w) if w else None,
            "w34_share_of_all_sign_clips_drawn": ((u["w34"] + u["w34_forced"]) / every) if every else None}


# ------------------------------------------------------------------ tests 7, 8, 9 (unguarded extra pack, after training)
def d_test_items(extra: str, words: list[dict], signers: dict, with_test8: bool = True) -> list[dict]:
    """[{'test', 'id', 'ref', 'feats', 'word', 'signer', 'word_kind'}] for tests 7, 8 and 9 (deterministic)."""
    erows = extra_rows(pack_columns(extra))
    pack = PointsPack(extra)
    test = {signer_id(p) for p in signers["test"]}
    kind_of = {(r["source_set"], r["word"]): r["kind"] for r in words}
    items, clips9, tight9 = [], {}, {}
    for r in erows:
        word = r["group"].split(":", 1)[1]
        if r["source"] == SRC_W34 and r["signer"] in test:
            raw = pack.raw(r["key"])
            c = prepare(raw)
            items.append({"test": "test7", "id": r["key"], "ref": [r["lemma"]], "feats": to_features(c.seq),
                          "word": word, "signer": r["signer"], "word_kind": kind_of[(SRC_W34, word)]})
            tc = tight_cut_raw(raw)
            tight9[r["key"]] = None if tc.fallback else (c.prepared.to25(tc.start), c.prepared.to25(tc.end))
            clips9.setdefault(r["signer"], {}).setdefault(r["lemma"], []).append(c)
        elif r["source"] == SRC_WLPSL and r["lemma"] and with_test8:
            c = prepare(pack.raw(r["key"]))
            items.append({"test": "test8", "id": r["key"], "ref": [r["lemma"]], "feats": to_features(c.seq),
                          "word": word, "signer": r["signer"], "word_kind": kind_of[(SRC_WLPSL, word)]})
    for it in build_test9(clips9, tight9, BanRuns(banned_runs(read_cslr(ROOT)))):
        items.append({"test": "test9", "id": it["id"], "ref": it["ref"], "feats": to_features(it["seq"]),
                      "word": None, "signer": it["signer"], "word_kind": None})
    return items


def test3_items(points: str) -> list[dict]:
    """Test 3 exactly as c_train_run.decode / b_train_run.decode make it: every psl.org.pk sentence clip
    (source 'fesf') of the stage-B pack, read whole; ref = its label (lemmas) or None."""
    cols = pack_columns(points)
    pack = PointsPack(points)
    out = []
    for k, s, g, lab in zip(cols["key"], cols["source"], cols["group"], cols["label"]):
        if str(s) == "fesf":
            out.append({"test": "test3", "id": str(k), "group": str(g), "ref": json.loads(str(lab)) if str(lab) else None,
                        "feats": to_features(prepare(pack.raw(str(k))).seq)})
    return out


@torch.no_grad()
def decode(model, a, tokens, device, with_test8: bool):
    rows = CT.decode(model, a, "C1", ALL, tokens, device)          # tests 2 to 6 exactly as stage C on set ALL
    for it in d_test_items(a.extra, read_words(a.words), read_signers(a.signers), with_test8):
        rows.append({"test": it["test"], "id": it["id"], "sentence": None, "group": it["word"], "ref": it["ref"],
                     "hyp": CT.run_model(model, it["feats"], tokens, device), "n_frames": len(it["feats"]),
                     "signer": it["signer"], "word_kind": it["word_kind"]})
    return rows


# ------------------------------------------------------------------ the run
def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    CT.read_lists(a)
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in B.OWN_FILES]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    t_start = time.time()
    device = pick_device(a.device)
    torch.manual_seed(a.seed)
    comp, tokens, info = build(a, a.arm, a.seed)
    info["diagnostics_first_examples"] = diagnostics(comp, a.diag_examples) if a.diag_examples else None
    print("diagnostics:", json.dumps(info["diagnostics_first_examples"]), flush=True)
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
    settings = {"stage": "D", "name": a.name or out.name, "arm": a.arm, "set": a.set, "seed": a.seed,
                "steps": a.steps, "batch": a.batch, "max_len": a.max_len, "amp": a.amp, "workers": a.workers,
                "smoke_model": bool(a.smoke_model), "n_sentences": a.n_sentences,
                "n_sentence_lists": len(info["sentence_lists"]), "n_sentences_total": info["sentences_total"],
                "lr": B.LR, "weight_decay": B.WEIGHT_DECAY, "warmup_frac": B.WARMUP_FRAC, "grad_clip": B.GRAD_CLIP,
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
                "n_tokens": len(tokens), "data": info, "example_kinds": stats["kinds"],
                "redrawn_too_long": stats["redrawn_too_long"], "train_seconds": round(t_train, 1),
                "test8_dropped": bool(info["wlpsl_findings"])}
    torch.save({"state_dict": model.state_dict(), "tokens": tokens, "settings": settings,
                "model_kwargs": {"n_signs": len(tokens), **kw}}, out / "model.pt")
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for st, lo, lr in curve:
            f.write(f"{st},{lo:.6f},{lr:.6e}\n")
    rows = decode(model, a, tokens, device, with_test8=not info["wlpsl_findings"])
    with open(out / "decoded.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    settings["n_decoded"] = len(rows)
    settings["decoded_per_test"] = {t: sum(1 for r in rows if r["test"] == t) for t in sorted({r["test"] for r in rows})}
    settings["total_seconds"] = round(time.time() - t_start, 1)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    fd = Path(a.folds_dir)
    inputs = {"points": {"path": str(a.points), "sha256": sha256(Path(a.points))},
              "extra_points": {"path": str(a.extra), "sha256": sha256(Path(a.extra))},
              "vocab": {"path": str(a.vocab), "sha256": sha256(Path(a.vocab))},
              "d_vocab": {"path": str(a.d_vocab), "sha256": sha256(Path(a.d_vocab))},
              "words": sha256(Path(a.words)), "signers": sha256(Path(a.signers)),
              "lists": {n: sha256(fd / n) for n in (F_SETS, F_TEST2, F_TEST5)},
              "sentence_lists": [{"file": x["file"], "sha256": x["sha256"]} for x in info["sentence_lists"]],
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
    ap.add_argument("--arm", choices=list(D_ARMS), required=True)
    ap.add_argument("--set", choices=[ALL], default=ALL)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--name", default=None, help="run name recorded in settings.json (default: the --out folder name)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="refused unless --force-amp (the plan runs without AMP)")
    ap.add_argument("--force-amp", action="store_true")
    ap.add_argument("--points", default=str(ROOT / B.PACK))
    ap.add_argument("--extra", default=str(ROOT / EXTRA_PACK), help="the stage-D extra pack (W34 + WLPSL)")
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"),
                    help="the stage-C sign list (lists and pools are checked against it)")
    ap.add_argument("--d-vocab", default=str(ROOT / D_VOCAB), help="the stage-D sign list (output layer)")
    ap.add_argument("--words", default=str(ROOT / D_WORDS))
    ap.add_argument("--signers", default=str(ROOT / D_SIGNERS))
    ap.add_argument("--folds-dir", default=str(ROOT / B_FOLDS))
    ap.add_argument("--pool-dir", default=str(ROOT / "configs/psl_sent/c_pools"), help="the stage-C list of seed 0")
    ap.add_argument("--d-pool-dir", default=str(ROOT / D_POOLS), help="the three new lists")
    ap.add_argument("--n-sentences", type=int, default=500_000, help="written sentences used from EACH list")
    ap.add_argument("--pieces", default=str(ROOT / PIECES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--diag-examples", type=int, default=DIAG_EXAMPLES)
    ap.add_argument("--smoke-model", action="store_true", help="LOCAL TESTS / REHEARSAL ONLY: 2 layers of width 32")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.amp and not a.force_amp:
        print("REFUSED: --amp (the plan runs in float32; add --force-amp to override)", flush=True)
        return 2
    if a.amp and not (a.device.startswith("cuda") or (a.device == "auto" and torch.cuda.is_available())):
        a.amp = False
    try:
        return run(a)
    except RefusedError as e:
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
