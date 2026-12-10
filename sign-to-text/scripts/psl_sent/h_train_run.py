r"""ONE stage-H run (PSL_SENTENCE_PLAN.md, Addendum 66, H.2): the frozen stage-X word model, with clips of the new
HFAD pack added to its training clips. Nothing else differs from x_train_run.py --part x1 --arm p0.

    python -I scripts/psl_sent/h_train_run.py --h-pack <psl_sent_h_points_v1.npz> --h-arm front|all4 \
        --part x1 --arm p0 --held-out HFAD3|ALL --steps 27658 --name H1_<arm>_<held>_27658 --out <runs>/<name> \
        [--h-people person101,person151] [every other option of x_train_run.py]

How: x_train_run is imported and two of its functions are wrapped for this process (its file is not edited):
  x1_plan       the plan of the stage-X run, then the stage-H rows are added to plan['train'] (h_data.train_rows: the
                entry has a token among the run's own HFAD word clips, the person is not held out, and for arm 'front'
                the camera is the front one), plan['people'] is counted again over all training clips, and the new
                pack's refused keys (h_data.forbidden) are added to plan['forbidden_extra'] (the examples' guard).
  own_training  the stage-X clips as before, then the stage-H rows are read through the new pack opened with a guard
                that refuses every clip that is not one of them (so no clip of a held-out person can be read).
Then x_train_run.main runs as always: same model, start, steps, examples (KComposer), seed and tests.
After a finished run h_run.json is written beside its outputs (arm, the new pack's SHA-256, the added clips by person
and camera, the words that gained people, the code hashes of the stage-H files).
Exit codes: those of x_train_run.py.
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

import x_train_run as X  # noqa: E402
from rumooz_ml.psl_sent import h_data as H  # noqa: E402
from rumooz_ml.psl_sent.b_data import BGuard, ForbiddenClipError, RefusedError  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.x_data import held_signers, people_per_word  # noqa: E402

STATE: dict = {}


def h_keys(path: str) -> list[str]:
    with np.load(path, allow_pickle=False) as z:
        keys = [str(k) for k in z["key"]]
        src = {str(s) for s in z["source"]}
    if src != {H.SRC_H} or any(not k.startswith(H.KEY_PREFIX) for k in keys):
        raise RefusedError(f"{path} is not a stage-H pack (sources {sorted(src)})")
    if len(set(keys)) != len(keys):
        raise RefusedError(f"{path} has a key twice")
    old = [k for k in keys if H.split_key(k)[:2] in H.OLD_FRONT]
    if old:                                  # a trial pack (--pack-old): those clips are in the stage-B pack already
        raise RefusedError(f"{path} holds {len(old)} clips of {H.OLD_FRONT}, which the stage-B pack already has")
    return keys


def patch(h_pack: str, arm: str, limit: int, people=None) -> None:
    orig_plan, orig_own = X.x1_plan, X.own_training
    keys = h_keys(h_pack)
    STATE.update(h_pack=str(h_pack), arm=arm, limit=int(limit), pack_clips=len(keys),
                 h_people=list(people) if people else None)

    def x1_plan(own, bcols, d_why, ewhy, held):
        plan = orig_plan(own, bcols, d_why, ewhy, held)
        hs = held_signers(held)
        gt = H.gloss_tokens(own)
        rows = H.train_rows(keys, gt, hs, arm, people)
        forb = H.forbidden(keys, rows, hs)
        clash = {r["key"] for r in rows} & (set(plan["forbidden_points"]) | set(plan["forbidden_extra"]) |
                                            {r["key"] for r in plan["train"]})
        if clash:
            raise ForbiddenClipError(f"{len(clash)} stage-H keys are also stage-X keys, e.g. {sorted(clash)[0]}")
        before = dict(plan["people"])
        plan["train"] = plan["train"] + rows
        plan["people"] = people_per_word(plan["train"])
        plan["forbidden_extra"] = dict(plan["forbidden_extra"], **forb)
        plan["h_forbidden"] = forb
        gained = {t: (before.get(t, 0), n) for t, n in plan["people"].items() if n != before.get(t, 0)}
        STATE.update(held=held, held_people=list(hs), h_rows=len(rows), h_forbidden=len(forb), gloss_tokens=len(gt),
                     h_words=len({r["token"] for r in rows}),
                     h_clips_by_person=dict(sorted(Counter(r["person"] for r in rows).items())),
                     h_clips_by_camera=dict(sorted(Counter(r["camera"] for r in rows).items())),
                     words_that_gained_people=len(gained),
                     people_per_word_after={str(k): v for k, v in sorted(Counter(plan["people"].values()).items())},
                     people_per_word_before={str(k): v for k, v in sorted(Counter(before.values()).items())})
        return plan

    def own_training(a, plan):
        by_tok, cnt = orig_own(a, plan)
        rows = [r for r in plan["train"] if r["pack"] == "h"]
        if a.smoke_subset:
            rows = rows[:a.smoke_subset]
        if limit:
            rows = rows[:limit]
        t0 = time.time()
        forb = plan["h_forbidden"]
        pack = PointsPack(h_pack, guard=BGuard(forb, forb))
        for r in rows:
            by_tok.setdefault(r["token"], []).append(prepare(pack.raw(r["key"])))
        del pack
        gc.collect()
        cnt = dict(cnt, h_clips_loaded=len(rows), h_seconds=round(time.time() - t0, 1), words_loaded=len(by_tok))
        STATE.update(h_clips_loaded=len(rows))
        print("stage H:", json.dumps({k: v for k, v in STATE.items() if k not in ("h_pack",)}), flush=True)
        return by_tok, cnt

    X.x1_plan, X.own_training = x1_plan, own_training


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--h-pack", required=True)
    ap.add_argument("--h-arm", required=True, choices=list(H.ARMS))
    ap.add_argument("--h-limit", type=int, default=0, help="TRIAL ONLY: the first N stage-H training clips")
    ap.add_argument("--h-people", default="", help="Addendum 69: only these persons of the new pack, e.g. "
                                                   "person101,person151 (default: every person not held out)")
    h, rest = ap.parse_known_args(argv)
    for flag, want in (("--part", "x1"), ("--arm", "p0")):
        if flag not in rest or rest[rest.index(flag) + 1] != want:
            print(f"REFUSED: a stage-H run is {flag} {want}")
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
        patch(h.h_pack, h.h_arm, h.h_limit, H.people_list(h.h_people))
    except (RefusedError, ValueError) as e:
        print(f"REFUSED: {e}")
        return 2
    rc = X.main(rest)
    if rc == 0 and not already and (out / "done.json").exists():
        files = [ROOT / "rumooz_ml/psl_sent/h_data.py", HERE / "h_train_run.py"]
        doc = dict(STATE, stage="H", plan=H.PLAN, h_pack_sha256=X.sha256(Path(h.h_pack)),
                   code={str(p.relative_to(ROOT)).replace("\\", "/"): X.sha256(p) for p in files})
        (out / "h_run.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
