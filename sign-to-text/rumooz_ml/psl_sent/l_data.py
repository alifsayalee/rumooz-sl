"""Stage L (PSL_SENTENCE_PLAN.md, Addendum 29.4): five ideas from the papers, tested on the stage K data and code.
Pure numpy / python (no torch). Stage K is the frozen base: its splits, its guarded pack and its KComposer are reused,
nothing of stage K is changed.

The runs (all 3,000 steps, batch and schedule as stage K; protocol S = five folds, each tested on one whole signer):
  L1     K0, K1   NO training variation: every training example is the clip as it is (whole clip, no speed change,
                  no augmentation, no strong variation); the sign and clip are drawn as stage K draws them
  L2     K0       smoothing and speed: a 3-frame moving average over time of the point coordinates (smooth3), then
                  the frame-to-frame differences of the 182 coordinate columns of the model input as extra input
                  channels (l2_features: 191 + 182 = 373 numbers per frame); stage K's training variation first,
                  the smoothing right before the features (the same for training and test clips)
  L3     K0, K1   gap filling (fill_gaps) on the prepared 25 fps clip, BEFORE stage K's training variation; the same
                  filling for the test clips
  L4G1..G3  K0    a model that sees only one group of points (mask_group, after the training variation, so a mirrored
                  example cannot bring the hidden hand back): G1 right hand + body, G2 left hand + body, G3 both hands
                  without the body
  L4S100..S300 K0 all points, training seed = stage K's seed of the fold + 100 / 200 / 300
  L5a    K1       random split 0: trained on the 42 signs B + O, tested on all 256 test clips (known = B + O,
                  unknown = U)
  L5b    K1       random split 0: 32 signs B plus one output OTHER whose training clips are those of the 10 signs O;
                  tested on all 256 test clips (groups B, O, U)
Total: 10 + 5 + 10 + 30 + 2 = 57 runs.

Point layout (features.py): the 49 points are body 0..6 (nose, shoulders, elbows, wrists), left hand 7..27, right hand
28..48 (MediaPipe's left / right hand slots); model input columns: body xy 0..13, left hand xy 14..55, right hand xy
56..97, left hand relative 98..139, right hand relative 140..181, flags 182..190 (7 body, left hand, right hand).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .b_data import ForbiddenClipError
from .compose import compose
from .features import BODY, FEAT_DIM, LHAND, N_BODY, N_POINTS, RHAND, PointSeq, Prepared, to_features
from .k_data import KComposer, split_parts, top_k_signs
from .pack import Clip

STEPS = 3000
MAX_GAP = 5                     # frames at 25 fps
SEED_OFFSETS = (100, 200, 300)
L5_SEED = 20261205
L5_N_UNKNOWN, L5_N_OTHER = 10, 10
OTHER = "other"
KEEP_KNOWN = 0.95
S_FOLDS = ("P1", "P2", "P3", "P4", "P5")
GROUPS = {"G1": "right hand + body", "G2": "left hand + body", "G3": "both hands, no body"}
HIDDEN = {"G1": (LHAND,), "G2": (RHAND,), "G3": (BODY,)}

N_COORD = 182                   # coordinate columns of the stage-K model input (0..181)
L2_FEAT_DIM = FEAT_DIM + N_COORD   # 373


def _coord_flag_col() -> np.ndarray:
    """For each coordinate column 0..181 of the model input, the column of the flag that says whether its point is
    found: body column c -> 182 + c // 2; left hand (absolute and relative) -> 189; right hand -> 190."""
    out = np.zeros(N_COORD, dtype=np.int64)
    out[0:14] = 182 + np.arange(14) // 2
    out[14:56] = 189
    out[56:98] = 190
    out[98:140] = 189
    out[140:182] = 190
    return out


COORD_FLAG_COL = _coord_flag_col()

# variant -> spec (arms, protocol, folds, and what changes against stage K)
VARIANTS = {
    "L1": {"arms": ("K0", "K1"), "protocol": "S", "variation": "none"},
    "L2": {"arms": ("K0",), "protocol": "S", "smooth_diff": True},
    "L3": {"arms": ("K0", "K1"), "protocol": "S", "fill": True},
    "L4G1": {"arms": ("K0",), "protocol": "S", "group": "G1"},
    "L4G2": {"arms": ("K0",), "protocol": "S", "group": "G2"},
    "L4G3": {"arms": ("K0",), "protocol": "S", "group": "G3"},
    "L4S100": {"arms": ("K0",), "protocol": "S", "seed_offset": 100},
    "L4S200": {"arms": ("K0",), "protocol": "S", "seed_offset": 200},
    "L4S300": {"arms": ("K0",), "protocol": "S", "seed_offset": 300},
    "L5a": {"arms": ("K1",), "protocol": "R", "folds": ("0",), "l5": "a"},
    "L5b": {"arms": ("K1",), "protocol": "R", "folds": ("0",), "l5": "b"},
}
# grid order (one shared queue): the wider input first, then the rest; every run is 3,000 steps
ORDER = ("L2", "L3", "L1", "L4G1", "L4G2", "L4G3", "L4S100", "L4S200", "L4S300", "L5a", "L5b")


def folds_of(variant: str) -> tuple[str, ...]:
    return tuple(VARIANTS[variant].get("folds", S_FOLDS))


def check_spec(variant: str, arm: str, protocol: str, fold: str) -> None:
    """Raises ValueError for a combination that is not a stage-L run."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; known {sorted(VARIANTS)}")
    v = VARIANTS[variant]
    if arm not in v["arms"]:
        raise ValueError(f"{variant}: arm {arm} not allowed (only {v['arms']})")
    if protocol != v["protocol"] or str(fold) not in folds_of(variant):
        raise ValueError(f"{variant}: protocol {v['protocol']} with folds {folds_of(variant)}, not {protocol} {fold}")


def run_name(variant: str, arm: str, protocol: str, fold: str, steps: int) -> str:
    if protocol == "R":
        return f"{variant}_{arm}_R_seed{fold}_{steps}"
    return f"{variant}_{arm}_{protocol}_{fold}_{steps}"


def all_runs(steps: int = STEPS) -> list[tuple]:
    """The 57 runs, in grid order: (variant, arm, protocol, fold, steps)."""
    out = []
    for v in ORDER:
        spec = VARIANTS[v]
        for arm in spec["arms"]:
            for f in folds_of(v):
                out.append((v, arm, spec["protocol"], f, int(steps)))
    return out


def k_run_seed(protocol: str, fold: str) -> int:
    """Stage K's run seed (k_train_run.run_seed, copied so this file needs no torch): R s -> s, S Pk -> k - 1."""
    if protocol == "R":
        return int(fold)
    if protocol == "S":
        return int(str(fold).lstrip("P")) - 1
    return 0


def run_seed(variant: str, protocol: str, fold: str) -> int:
    return k_run_seed(protocol, fold) + int(VARIANTS[variant].get("seed_offset", 0))


# ------------------------------------------------------------------ L3: gap filling
def _runs_of_false(found_1d: np.ndarray) -> list[tuple[int, int]]:
    """[(a, b)] inclusive runs of False."""
    out, t, n = [], 0, len(found_1d)
    while t < n:
        if not found_1d[t]:
            a = t
            while t < n and not found_1d[t]:
                t += 1
            out.append((a, t - 1))
        else:
            t += 1
    return out


def fill_gaps(seq: PointSeq, max_gap: int = MAX_GAP) -> PointSeq:
    """A point missing for at most `max_gap` consecutive frames with a found frame on both sides is filled on a straight
    line between those two frames and marked found. Longer gaps and gaps at the start or the end stay missing. Units:
    each of the 7 body points alone; each hand as one unit (its 21 points are found or missing together: a frame
    counts as found for the hand only when all 21 points are found, and a filled frame gets all 21 points)."""
    xy, found = seq.xy.copy(), seq.found.copy()
    t_len = len(seq)
    units = [[j] for j in range(N_BODY)] + [list(range(LHAND.start, LHAND.stop)), list(range(RHAND.start, RHAND.stop))]
    for u in units:
        uf = found[:, u].all(axis=1)
        for a, b in _runs_of_false(uf):
            if a == 0 or b == t_len - 1 or b - a + 1 > max_gap:
                continue
            p, q = a - 1, b + 1
            w = ((np.arange(a, b + 1) - p) / float(q - p)).astype(np.float32)[:, None, None]
            xy[a:b + 1, u] = (1.0 - w) * xy[p, u][None] + w * xy[q, u][None]
            found[a:b + 1, u] = True
    xy[~found] = 0.0
    return PointSeq(xy.astype(np.float32), found)


# ------------------------------------------------------------------ L2: smoothing and differences
def smooth3(seq: PointSeq) -> PointSeq:
    """3-frame moving average over time (frames t-1, t, t+1), per point, over the frames where that point is found
    only; a missing frame stays missing (0) and never enters a found frame's average; flags unchanged. At the clip
    ends the window has two frames."""
    xy, f = seq.xy.astype(np.float64), seq.found
    w = f.astype(np.float64)[..., None]
    num = xy * w
    den = w.copy()
    num_s, den_s = num.copy(), den.copy()
    num_s[1:] += num[:-1]
    den_s[1:] += den[:-1]
    num_s[:-1] += num[1:]
    den_s[:-1] += den[1:]
    out = np.where(f[..., None], num_s / np.maximum(den_s, 1.0), 0.0).astype(np.float32)
    return PointSeq(out, f.copy())


def diff_channels(feats: np.ndarray) -> np.ndarray:
    """(T, 191) model input -> (T, 182) frame-to-frame differences of the coordinate columns 0..181:
    d[t] = f[t] - f[t - 1] where the column's point is found in both frames t and t - 1, else 0; d[0] = 0."""
    f = np.asarray(feats, dtype=np.float32)
    out = np.zeros((len(f), N_COORD), dtype=np.float32)
    if len(f) < 2:
        return out
    ok = (f[:, COORD_FLAG_COL] > 0.5)
    both = ok[1:] & ok[:-1]
    out[1:] = np.where(both, f[1:, :N_COORD] - f[:-1, :N_COORD], 0.0)
    return out


def l2_features(seq: PointSeq) -> np.ndarray:
    """(T, 373): the stage-K input of the point sequence, then its 182 difference channels."""
    f = to_features(seq)
    return np.concatenate([f, diff_channels(f)], axis=1)


# ------------------------------------------------------------------ L4: groups of points
def mask_group(seq: PointSeq, group: str) -> PointSeq:
    """The points outside the group set to missing (flag False, xy 0): G1 hides the left hand, G2 the right hand, G3
    the 7 body points."""
    if group not in HIDDEN:
        raise ValueError(f"unknown group {group!r}")
    xy, f = seq.xy.copy(), seq.found.copy()
    for sl in HIDDEN[group]:
        f[:, sl] = False
        xy[:, sl] = 0.0
    return PointSeq(xy, f)


# ------------------------------------------------------------------ the per-run pipeline (training and test alike)
@dataclass(frozen=True)
class LPipeline:
    fill: bool = False             # L3, on the prepared clip (before the training variation)
    smooth_diff: bool = False      # L2, right before the features
    group: str | None = None       # L4 G1..G3, right before the features

    @property
    def in_dim(self) -> int:
        return L2_FEAT_DIM if self.smooth_diff else FEAT_DIM

    def pre(self, seq: PointSeq) -> PointSeq:
        return fill_gaps(seq) if self.fill else seq

    def post(self, seq: PointSeq) -> PointSeq:
        if self.group:
            seq = mask_group(seq, self.group)
        if self.smooth_diff:
            seq = smooth3(seq)
        return seq

    def features(self, seq: PointSeq) -> np.ndarray:
        return l2_features(seq) if self.smooth_diff else to_features(seq)

    def test_features(self, seq: PointSeq) -> np.ndarray:
        """A test clip (prepared 25 fps sequence) -> model input: pre, post, features (no variation)."""
        return self.features(self.post(self.pre(seq)))

    def describe(self) -> dict:
        return {"fill_gaps": self.fill, "max_gap": MAX_GAP if self.fill else None, "smooth3_and_diff": self.smooth_diff,
                "group": self.group, "group_points": GROUPS.get(self.group) if self.group else "all 49",
                "in_dim": self.in_dim}


def pipeline_of(variant: str) -> LPipeline:
    v = VARIANTS[variant]
    return LPipeline(fill=bool(v.get("fill")), smooth_diff=bool(v.get("smooth_diff")), group=v.get("group"))


def variation_of(variant: str) -> str:
    return VARIANTS[variant].get("variation", "k")


def with_seq(c: Clip, seq: PointSeq) -> Clip:
    return Clip(c.key, c.signer, c.gloss, Prepared(seq, c.prepared.src_t, c.prepared.width_case), c.cut_start,
                c.cut_end, c.cut_ok)


class LComposer(KComposer):
    """Stage K's KComposer (same draws, same guard), with:
      variation 'k'    stage K's variation exactly (compose + B_AUG, strong variation with probability 0.5);
      variation 'none' the drawn clip as it is (L1);
    and the run's pipeline: pre() once on every training clip at the start (L3), post() and features() on every
    example (L2, L4). With LPipeline() and variation 'k' every example equals KComposer's."""

    def __init__(self, clips_by_token: dict[str, list], tokens: Sequence[str], max_len: int, seed: int,
                 forbidden_keys: Iterable[str] = (), pipeline: LPipeline = LPipeline(), variation: str = "k"):
        super().__init__(clips_by_token, tokens, max_len, seed, forbidden_keys)
        if variation not in ("k", "none"):
            raise ValueError(f"variation {variation!r}")
        self.pipe, self.variation = pipeline, variation
        if pipeline.fill:
            self.clips = {t: [with_seq(c, pipeline.pre(c.seq)) for c in cl] for t, cl in self.clips.items()}

    def example_counted(self, i: int, phase: int = 0):
        rng = np.random.default_rng([self.seed, phase, int(i)])
        for k in range(self.MAX_TRIES):
            t = self.single_tokens[int(rng.integers(len(self.single_tokens)))]
            cl = self.clips[t]
            c = cl[int(rng.integers(len(cl)))]
            if self.variation == "none":
                seq, kind = c.seq.copy(), "none"
            else:
                seq = compose([c], "tight_smooth", rng, self.cfg, {c.key: None})
                kind = "single"
                if rng.random() < self.strong_share:
                    seq = self.strong_variation(rng, seq)
                    kind = "single+strong"
            if 2 <= len(seq) <= self.max_len:
                return self.pipe.features(self.pipe.post(seq)), [t], kind, k
        raise RuntimeError(f"no example of at most {self.max_len} frames in {self.MAX_TRIES} tries")


# ------------------------------------------------------------------ L5: unknown signs
def l5_sign_sets(tokens: Sequence[str], seed: int = L5_SEED) -> dict[str, list[str]]:
    """U (10 unknown signs), O (10 other signs) and B (the remaining 32), drawn once with numpy default_rng(seed):
    a permutation of the sign indices, U = the first 10, O = the next 10. Each list in sign order."""
    n = len(tokens)
    if n < L5_N_UNKNOWN + L5_N_OTHER + 1:
        raise ValueError("too few signs for L5")
    perm = np.random.default_rng(seed).permutation(n)
    u = sorted(int(i) for i in perm[:L5_N_UNKNOWN])
    o = sorted(int(i) for i in perm[L5_N_UNKNOWN:L5_N_UNKNOWN + L5_N_OTHER])
    b = sorted(int(i) for i in perm[L5_N_UNKNOWN + L5_N_OTHER:])
    return {"U": [tokens[i] for i in u], "O": [tokens[i] for i in o], "B": [tokens[i] for i in b]}


def l5_mapping(part: str, tokens: Sequence[str], sets: dict) -> tuple[list[str], dict, dict]:
    """-> (output tokens, sign token -> output token or None (never trained), sign token -> test group).
    a: outputs = the 42 signs of B + O (sign order); groups known (B + O) / unknown (U).
    b: outputs = the 32 signs of B (sign order) + OTHER; O -> OTHER; groups B / O / U."""
    if OTHER in tokens:
        raise ValueError(f"{OTHER!r} is a sign of the data; choose another name")
    b, o, u = set(sets["B"]), set(sets["O"]), set(sets["U"])
    if b & o or b & u or o & u or (b | o | u) != set(tokens):
        raise ValueError("the L5 sign sets are not a partition of the signs")
    if part == "a":
        outs = [t for t in tokens if t in b or t in o]
        mp = {t: (t if t in b or t in o else None) for t in tokens}
        grp = {t: ("known" if t in b or t in o else "unknown") for t in tokens}
    elif part == "b":
        outs = [t for t in tokens if t in b] + [OTHER]
        mp = {t: (t if t in b else (OTHER if t in o else None)) for t in tokens}
        grp = {t: ("B" if t in b else ("O" if t in o else "U")) for t in tokens}
    else:
        raise ValueError(part)
    return outs, mp, grp


# ------------------------------------------------------------------ the training plan of a run (no data read)
def training_plan(variant: str, sp: dict, protocol: str, fold: str) -> dict:
    """What a run may train on, from the stage-K splits only:
      train_ids   the training clips used (stage K's training part of the fold; L5: only signs with an output)
      test_ids    the fold's test clips (all of them, also L5's unknown signs)
      out_tokens  the model's outputs (index i + 1; 0 = blank)
      target      clip id -> output token for every training clip used
      group       test clip id -> test group (L5) or None
      forbidden   the clips the guarded pack must refuse: the test clips; L5 also every clip of the U signs
    Raises ForbiddenClipError when a training clip is forbidden (a broken splits file)."""
    train, test = split_parts(sp, protocol, fold)
    both = set(train) & set(test)
    if both:
        raise ForbiddenClipError(f"{len(both)} clips are in both parts of {protocol} {fold}, e.g. {sorted(both)[0]}")
    tokens = list(sp["tokens"])
    clips = sp["clips"]
    forbidden = set(test)
    group = {k: None for k in test}
    l5 = VARIANTS[variant].get("l5")
    sets = None
    if l5:
        sets = l5_sign_sets(tokens)
        outs, mp, grp = l5_mapping(l5, tokens, sets)
        forbidden |= {k for k, c in clips.items() if c["token"] in set(sets["U"])}
        used = [k for k in train if mp[clips[k]["token"]] is not None]
        target = {k: mp[clips[k]["token"]] for k in used}
        group = {k: grp[clips[k]["token"]] for k in test}
    else:
        outs, used = tokens, list(train)
        target = {k: clips[k]["token"] for k in used}
    bad = [k for k in used if k in forbidden]
    if bad:
        raise ForbiddenClipError(f"training refuses {len(bad)} forbidden clips, e.g. {bad[0]}")
    return {"train_ids": used, "test_ids": list(test), "out_tokens": list(outs), "target": target, "group": group,
            "forbidden": forbidden, "l5_sets": sets}


# ------------------------------------------------------------------ scoring helpers
def vote(score_lists: Sequence[Sequence[float]]) -> tuple[np.ndarray, int]:
    """Sum of the one-sign log-scores of several models for one clip -> (sum, index of the best; a tie goes to the
    lower index)."""
    s = np.sum(np.asarray(score_lists, dtype=np.float64), axis=0)
    return s, top_k_signs(s, 1)[0]


def auc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """Area under the ROC curve = P(score of a random positive > score of a random negative), ties count one half."""
    p, n = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    if len(p) == 0 or len(n) == 0:
        return None
    gt = (p[:, None] > n[None, :]).sum()
    eq = (p[:, None] == n[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(p) * len(n)))


def reject_at_keep(known: Sequence[float], unknown: Sequence[float], keep: float = KEEP_KNOWN) -> dict:
    """Threshold = the ceil(keep * n)-th highest known score; a clip is accepted when its score >= the threshold.
    -> threshold, share of known clips kept (>= keep; more with ties), share of unknown clips rejected."""
    k, u = np.sort(np.asarray(known, dtype=np.float64))[::-1], np.asarray(unknown, dtype=np.float64)
    if len(k) == 0:
        return {"threshold": None, "known_kept": None, "unknown_rejected": None}
    thr = float(k[max(1, math.ceil(keep * len(k))) - 1])
    return {"threshold": thr, "known_kept": float((k >= thr).mean()),
            "unknown_rejected": float((u < thr).mean()) if len(u) else None}
