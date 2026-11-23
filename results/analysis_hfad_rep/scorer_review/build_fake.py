"""Build fake HFAD_REP grids (42 runs x 7 test sets) in train.run_one's on-disk format.

    python -I build_fake.py real0|real1|syn:<scenario> <out_dir>

real*: logits are REAL model outputs of the Spreadthesign grid (J, 6 seeds), re-labelled. ctrl / dup / pair are byte
copies of the ST runs (logits; JSON settings, train_clips, hashes kept), so the reproduction gate must read "exact"
against the real ST reference. hfad_t / hassan_t / p205 / p205_cut are synthesised from the real hfad / hassan
logits by perturbation (shared per seed + per arm), and real1 also quantises some sets to create ties.
syn:<scenario>: synthetic logits designed to land on a chosen side of a rule boundary (see SCEN).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakelib as F  # noqa: E402

PAK_KAGGLE_HASH = "538c7208953a"


def xt_meta():
    m = json.loads(json.dumps(F.extra_test_meta()))
    m["paksign"]["hash"] = PAK_KAGGLE_HASH
    return m


def st_json(stem):
    return json.loads((F.ST / f"{stem}.json").read_text(encoding="utf-8"))


REAL_MAPS = {
    # arm -> (ST condition, seed offset); ctrl/dup/pair must be identity (reproduction gate)
    "real0": {"ctrl": ("ctrl", 0), "dup": ("dup", 0), "pair": ("pair", 0), "rep": ("st", 0), "pair_t": ("mix", 0),
              "dup_t": ("pair", 2), "rep_t": ("mix", 3)},
    "real1": {"ctrl": ("ctrl", 0), "dup": ("dup", 0), "pair": ("pair", 0), "rep": ("ctrl", 1), "pair_t": ("pair", 1),
              "dup_t": ("mix", 1), "rep_t": ("st", 4)},
}


def build_real(kind, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    mp = REAL_MAPS[kind]
    main_clips = st_json("ctrl__shots-2__seed-0")["train_clips"]
    xt = xt_meta()
    for arm in F.ARMS:
        sc, off = mp[arm]
        for s in range(6):
            ss = (s + off) % 6
            sstem = f"{sc}__shots-{'2' if sc in ('ctrl', 'dup', 'st') else '0'}__seed-{ss}"
            lg = {t: F.align_st(sstem, t) for t in ("hfad", "hassan", "paksign")}
            g = np.random.default_rng(1000 * s + 7)        # shared per seed (a "test-set recording" effect)
            ga = np.random.default_rng(1000 * s + 11 + F.ARMS.index(arm) + (50 if kind == "real1" else 0))
            sd_h, sd_s = lg["hfad"].std(), lg["hassan"].std()
            hf = lg["hfad"]
            hs = lg["hassan"]
            lg["hfad_t"] = hf + 0.35 * sd_h * g.normal(size=hf.shape) + 0.15 * sd_h * ga.normal(size=hf.shape)
            lg["hassan_t"] = hs + 0.35 * sd_s * g.normal(size=hs.shape) + 0.15 * sd_s * ga.normal(size=hs.shape)
            perm = np.random.default_rng(99).permutation(100)   # p205: hfad rows of OTHER words' noise pattern
            p = hf.copy()
            p += 0.8 * sd_h * g.normal(size=hf.shape) + 0.2 * sd_h * ga.normal(size=hf.shape)
            # weaken the true class a little (a harder recording)
            classes = st_json(sstem)["class_order"]
            cid = {c: i for i, c in enumerate(classes)}
            tr = [cid[w] for (w, *_r) in F.test_rows("p205")]
            p[np.arange(100), tr] -= 0.5 * sd_h
            lg["p205"] = p
            lg["p205_cut"] = p + 0.25 * sd_h * g.normal(size=hf.shape)
            if kind == "real1":   # ties: quantise two sets coarsely
                lg["p205"] = np.round(lg["p205"] / (0.5 * sd_h)) * (0.5 * sd_h)
                lg["hassan_t"] = np.round(lg["hassan_t"] / (0.5 * sd_s)) * (0.5 * sd_s)
            if arm in ("ctrl", "dup", "pair"):
                rec = st_json(stem := F.stem(arm, s))
                rec["extra_test_sets"] = xt
                rec["config_file"] = "/kaggle/tmp/rumooz_code/rumooz/configs/experiments/rep/rep_grid.yaml"
                F.write_run(out, arm, s, rec, lg)
                for t in ("hfad", "hassan", "paksign"):   # byte copies of the real outputs
                    for k in ("__logits.npy", "__pred.csv"):
                        shutil.copyfile(F.ST / f"{stem}{F.suf(t)}{k}", out / f"{stem}{F.suf(t)}{k}")
            else:
                tmpl = st_json(f"ctrl__shots-2__seed-{s}" if F.SHOTS[arm] == 2 else f"pair__shots-0__seed-{s}")
                rec = F.make_json(arm, s, tmpl, main_clips)
                rec["extra_test_sets"] = xt
                F.write_run(out, arm, s, rec, lg)
    print("wrote", out)


# ------------------------------------------------------------------ synthetic
# boost[arm][test] = extra logit on the true class (on top of B0); sd_seed: per (arm, test, seed) jitter of the boost
SCEN = {}


def scen(name, **kw):
    SCEN[name] = kw


B = {a: {t: 0.0 for t in F.TESTS} for a in F.ARMS}


def boosts(**over):
    b = json.loads(json.dumps(B))
    for k, v in over.items():
        a, t = k.split("__")
        ts = F.TESTS if t == "all" else [t]
        for tt in ts:
            b[a][tt] += v
    return b


def build_syn(name, out: Path, params=None):
    p = dict(SCEN[name])
    if params:
        p.update(params)
    out.mkdir(parents=True, exist_ok=True)
    main_clips = st_json("ctrl__shots-2__seed-0")["train_clips"]
    classes = st_json("ctrl__shots-2__seed-0")["class_order"]
    cid = {c: i for i, c in enumerate(classes)}
    b = p["boost"]
    sd_seed = p.get("sd_seed", 0.05)
    noise = p.get("noise", 0.5)
    b0 = p.get("b0", 2.0)
    wordfx = p.get("wordfx")            # optional {(arm, word_id): extra}
    quant = p.get("quant")              # optional grid step -> ties
    xt = xt_meta()
    trs = {t: F.test_rows(t) for t in F.TESTS}
    for ai, arm in enumerate(F.ARMS):
        tmpl = st_json(f"ctrl__shots-2__seed-0" if F.SHOTS[arm] == 2 else "pair__shots-0__seed-0")
        for s in range(6):
            rec = F.make_json(arm, s, tmpl, main_clips)
            rec["extra_test_sets"] = xt
            lg = {}
            for ti, t in enumerate(F.TESTS):
                n = len(trs[t])
                base = np.random.default_rng(10_000 + 100 * s + ti).normal(size=(n, 100))
                clip_fx = np.random.default_rng(20_000 + ti).normal(size=n) * p.get("clip_sd", 1.0)
                arm_n = noise * np.random.default_rng(30_000 + 1000 * ai + 100 * s + ti).normal(size=(n, 100))
                jit = sd_seed * np.random.default_rng(40_000 + 1000 * ai + 100 * s + ti).normal()
                x = base + arm_n
                tr = np.array([cid[w] for (w, *_r) in trs[t]])
                add = b0 + clip_fx + b[arm][t] + jit
                if wordfx:
                    add = add + np.array([wordfx.get(f"{arm}|{w}", 0.0) + wordfx.get(f"{arm}|{t}|{w}", 0.0)
                                          for (w, *_r) in trs[t]])
                x[np.arange(n), tr] += add
                if quant:
                    x = np.round(x / quant) * quant
                lg[t] = x
            F.write_run(out, arm, s, rec, lg)
    print("wrote", out, name)


# scenarios -----------------------------------------------------------------------------------
scen("helped", boost=boosts(rep__hassan=0.6, rep__paksign=0.6, rep_t__hassan_t=0.6, rep_t__paksign=0.6,
                            rep__hfad=1.0))
scen("hurt", boost=boosts(rep__hassan=-0.6, rep__paksign=-0.6, rep_t__hassan_t=-0.6, rep_t__paksign=-0.6))
scen("unclear_small", boost=boosts(rep__hassan=0.05, rep__paksign=0.05, rep_t__hassan_t=-0.05, rep_t__paksign=0.0))
# summary clearly up, hassan very positive, paksign clearly negative -> blocked (UNCLEAR)
scen("blocked", boost=boosts(rep__hassan=2.0, rep__paksign=-0.6, rep_t__hassan_t=-2.0, rep_t__paksign=0.6))
# summary up, hassan positive, paksign slightly negative (not clearly) -> UNCLEAR by "both"
scen("one_set", boost=boosts(rep__hassan=1.2, rep__paksign=-0.04, rep_t__hassan_t=1.2, rep_t__paksign=-0.04))
# floor active: tiny seed jitter, effect sized so that the floor decides (tuned with tune.py)
scen("floor_active", boost=boosts(rep__hassan=0.25, rep__paksign=0.25, rep_t__hassan_t=0.25, rep_t__paksign=0.25),
     sd_seed=0.0, noise=0.05)
scen("floor_inactive", boost=boosts(rep__hassan=0.25, rep__paksign=0.25, rep_t__hassan_t=0.25, rep_t__paksign=0.25),
     sd_seed=0.6, noise=0.5)
# role blocked by top-1 harm: ctrl strong on paksign, dup much weaker, rep in between
scen("role_blocked", boost=boosts(ctrl__paksign=1.5, rep__hassan=0.6, rep__paksign=0.7, ctrl__hassan=0.0),
     clip_sd=0.3)
# Q1: Tasks costs (ctrl weaker on *_t); Q1 gains; Q4 both readings
scen("q1_costs", boost=boosts(ctrl__hfad_t=-0.5, ctrl__hassan_t=-0.5, pair_t__hfad_t=0.8, pair_t__hassan_t=0.8,
                              pair_t__p205=0.8, pair_t__hfad=-0.8, pair_t__hassan=-0.8, pair_t__paksign=-0.8))
scen("q1_gains", boost=boosts(ctrl__hfad_t=0.5, ctrl__hassan_t=0.5, pair_t__hfad_t=-0.1, pair_t__hfad=0.1))
scen("ties", boost=boosts(rep__hassan=0.3, rep__paksign=0.3, ctrl__hfad_t=-0.2), quant=0.5)


def main():
    kind, out = sys.argv[1], Path(sys.argv[2])
    params = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None
    if out.exists():
        shutil.rmtree(out)
    if kind.startswith("real"):
        build_real(kind, out)
    else:
        nm = kind.split(":", 1)[1]
        if params and "boost_over" in params:
            params["boost"] = boosts(**params.pop("boost_over"))
        build_syn(nm, out, params)
    F.make_ref(out, out.parent / (out.name + "_ref"))


if __name__ == "__main__":
    main()
