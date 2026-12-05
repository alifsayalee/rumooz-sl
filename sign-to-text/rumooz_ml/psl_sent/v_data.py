"""Stage V (PSL_SENTENCE_PLAN.md, Addendum 35): gap filling and voting on the word models. Pure numpy / python (no
torch). Stages K, L and W are the frozen base: l_data.LPipeline / LComposer (fill_gaps, mask_group), w_data's W34 curve
plan and stage K's splits are reused unchanged; this file only says which runs exist and what each one changes.

A variant changes (the code of stage L, unchanged):
  B          nothing: a repeat of the base line with the same seed (LPipeline(), stage K's variation = KComposer)
  F          gap filling (l_data.fill_gaps, on the prepared clip before the training variation; the same for test clips)
  G1, G2, G3 a model that sees only one group of points (l_data.mask_group after the training variation; the same for
             test clips): G1 right hand + body, G2 left hand + body, G3 both hands without the body
  S100..S300 all points, the base line's training seed + 100 / + 200 / + 300
  FG1..FG3   gap filling and a group together

Settings (all 3,000 steps, batch 32, stage K's training loop):
  w34       the word model of stage W (Addendum 31, W.1): start from C1_ALL_seed0, 81 outputs, test = the 853 clips of the
            8 test signers. n = 26 (order 0): B, F, G1-G3, S100-S300, FG1-FG3 (11 runs, each saves its model file);
            n = 8 (orders 0, 1, 2): F, G1-G3, S100-S300 (21 runs). Seed = the order seed + the variant's offset.
  paksign   arm K1 of stage K, protocol S (start from D1_ALL_seed0_8N, five folds P1..P5, each tested on one whole
            signer): G1-G3, S100-S300, FG1-FG3 (45 runs). Seed = stage K's seed of the fold (k - 1) + the offset.
Total 11 + 21 + 45 = 77 runs.

A run is (setting, variant, a, b, steps): w34 -> a = n, b = order seed; paksign -> a = "S" (protocol), b = fold.
"""
from __future__ import annotations

from typing import Sequence

from .b_data import ForbiddenClipError
from .k_data import split_parts
from .l_data import GROUPS, LPipeline

PLAN = "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 35"
STEPS = 3000
S_FOLDS = ("P1", "P2", "P3", "P4", "P5")
W34_ARM = "c1"                     # start from C1_ALL_seed0 (w_data.C1_MODEL)
PAKSIGN_ARM = "K1"                 # start from D1_ALL_seed0_8N (k_train_run.D_MODEL)
SETTINGS = ("w34", "paksign")

# variant -> what it changes against the base line of its setting
VARIANTS = {
    "B": {"fill": False, "group": None, "seed_offset": 0},
    "F": {"fill": True, "group": None, "seed_offset": 0},
    "G1": {"fill": False, "group": "G1", "seed_offset": 0},
    "G2": {"fill": False, "group": "G2", "seed_offset": 0},
    "G3": {"fill": False, "group": "G3", "seed_offset": 0},
    "S100": {"fill": False, "group": None, "seed_offset": 100},
    "S200": {"fill": False, "group": None, "seed_offset": 200},
    "S300": {"fill": False, "group": None, "seed_offset": 300},
    "FG1": {"fill": True, "group": "G1", "seed_offset": 0},
    "FG2": {"fill": True, "group": "G2", "seed_offset": 0},
    "FG3": {"fill": True, "group": "G3", "seed_offset": 0},
}
GROUP_VARIANTS = ("G1", "G2", "G3")
SEED_VARIANTS = ("S100", "S200", "S300")
FILLED_GROUP_VARIANTS = ("FG1", "FG2", "FG3")

# the blocks of the grid: (setting, a, b values, variants), in grid order
W34_N26 = (26, (0,), ("B", "F") + GROUP_VARIANTS + SEED_VARIANTS + FILLED_GROUP_VARIANTS)
W34_N8 = (8, (0, 1, 2), ("F",) + GROUP_VARIANTS + SEED_VARIANTS)
PAKSIGN_S = ("S", S_FOLDS, GROUP_VARIANTS + SEED_VARIANTS + FILLED_GROUP_VARIANTS)
BLOCKS = (("w34",) + W34_N26, ("w34",) + W34_N8, ("paksign",) + PAKSIGN_S)
SAVE_MODEL_N = 26                  # the w34 runs with n = 26 save their model file
N_RUNS = 77


def pipeline_of(variant: str) -> LPipeline:
    """The stage-L pipeline of a variant (no smoothing / differences in stage V: the input stays 191 numbers)."""
    v = VARIANTS[variant]
    return LPipeline(fill=bool(v["fill"]), smooth_diff=False, group=v["group"])


def variation_of(variant: str) -> str:
    """Every stage-V variant keeps stage K's training variation ('k' in l_data.LComposer)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    return "k"


def describe(variant: str) -> dict:
    v = VARIANTS[variant]
    return {"variant": variant, "fill_gaps": v["fill"], "group": v["group"],
            "group_points": GROUPS.get(v["group"]) if v["group"] else "all 49", "seed_offset": v["seed_offset"]}


def check_spec(setting: str, variant: str, a, b) -> None:
    """Raises ValueError for a combination that is not a stage-V run."""
    if setting not in SETTINGS:
        raise ValueError(f"unknown setting {setting!r}; known {SETTINGS}")
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; known {sorted(VARIANTS)}")
    if setting == "w34":
        try:
            n, o = int(a), int(b)
        except (TypeError, ValueError) as e:
            raise ValueError(f"w34: n and order seed must be integers, not {a!r} {b!r}") from e
        for nn, orders, vs in (W34_N26, W34_N8):
            if n == nn:
                if o not in orders:
                    raise ValueError(f"w34 n = {n}: order seed {o} not in {orders}")
                if variant not in vs:
                    raise ValueError(f"w34 n = {n}: variant {variant} not run (only {vs})")
                return
        raise ValueError(f"w34: n = {n} is not a stage-V setting (only 26 and 8)")
    if str(a) != "S" or str(b) not in S_FOLDS:
        raise ValueError(f"paksign: protocol S with folds {S_FOLDS}, not {a} {b}")
    if variant not in PAKSIGN_S[2]:
        raise ValueError(f"paksign: variant {variant} not run (only {PAKSIGN_S[2]})")


def run_name(setting: str, variant: str, a, b, steps: int) -> str:
    if setting == "w34":
        return f"V1_{variant}_n{int(a):02d}_o{int(b)}_{int(steps)}"
    return f"V2_{variant}_{PAKSIGN_ARM}_{a}_{b}_{int(steps)}"


def all_runs(steps: int = STEPS) -> list[tuple]:
    """The 77 runs in grid order (one shared queue): w34 n = 26, then w34 n = 8 (order by order), then PakSign (fold
    by fold); within a block the variants in table order. (setting, variant, a, b, steps), a and b as strings."""
    out = []
    for setting, a, bs, vs in BLOCKS:
        for b in bs:
            for v in vs:
                out.append((setting, v, str(a), str(b), int(steps)))
    return out


def saves_model(setting: str, a) -> bool:
    return setting == "w34" and int(a) == SAVE_MODEL_N


def k_fold_seed(fold: str) -> int:
    """Stage K's run seed of protocol S fold Pk: k - 1 (k_train_run.run_seed, copied so this file needs no torch)."""
    return int(str(fold).lstrip("P")) - 1


def run_seed(setting: str, variant: str, a, b) -> int:
    """w34: order seed + offset (the stage-W run's seed is its order seed); paksign: k - 1 + offset."""
    off = int(VARIANTS[variant]["seed_offset"])
    if setting == "w34":
        return int(b) + off
    return k_fold_seed(str(b)) + off


# ------------------------------------------------------------------ the PakSign training plan (no data read)
def paksign_plan(sp: dict, fold: str) -> dict:
    """What a PakSign run may train on, from the stage-K splits only (as l_data.training_plan for a variant without L5):
      train_ids   stage K's training part of protocol S fold `fold`
      test_ids    the fold's test clips (one whole signer)
      out_tokens  the 52 signs (index i + 1; 0 = blank)
      target      clip id -> sign token
      forbidden   the test clips (the guarded pack refuses them)
    Raises ForbiddenClipError when a clip is in both parts (a broken splits file)."""
    train, test = split_parts(sp, "S", fold)
    both = set(train) & set(test)
    if both:
        raise ForbiddenClipError(f"{len(both)} clips are in both parts of S {fold}, e.g. {sorted(both)[0]}")
    clips = sp["clips"]
    forbidden = set(test)
    bad = [k for k in train if k in forbidden]
    if bad:
        raise ForbiddenClipError(f"training refuses {len(bad)} forbidden clips, e.g. {bad[0]}")
    return {"train_ids": list(train), "test_ids": list(test), "out_tokens": list(sp["tokens"]),
            "target": {k: clips[k]["token"] for k in train}, "group": {k: None for k in test},
            "forbidden": forbidden, "l5_sets": None}


# ------------------------------------------------------------------ votes (used by the scorer)
def vote_members(kind: str) -> tuple[str, ...]:
    """The members of a vote other than the base line ('base' = the base line of the setting, 'F' = the filling run):
      seeds          base + S100 + S200 + S300
      groups         base + G1 + G2 + G3
      filled_groups  F + FG1 + FG2 + FG3"""
    if kind == "seeds":
        return ("base",) + SEED_VARIANTS
    if kind == "groups":
        return ("base",) + GROUP_VARIANTS
    if kind == "filled_groups":
        return ("F",) + FILLED_GROUP_VARIANTS
    raise ValueError(kind)


def turned(base_ok: Sequence[bool], vote_ok: Sequence[bool]) -> dict:
    """Clips the vote turned right (base line wrong, vote right) and turned wrong (base line right, vote wrong)."""
    if len(base_ok) != len(vote_ok):
        raise ValueError("different numbers of clips")
    r = sum(1 for b, v in zip(base_ok, vote_ok) if (not b) and v)
    w = sum(1 for b, v in zip(base_ok, vote_ok) if b and (not v))
    return {"turned_right": r, "turned_wrong": w, "net": r - w}
