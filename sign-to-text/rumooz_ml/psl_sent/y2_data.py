"""Stage Y2 (PSL_SENTENCE_PLAN.md, Addendum 49): the second round of made-up signers. Pure numpy / python (no torch).
Built ON TOP of the frozen stage-Y code (y_data: the cut, the one-signer draw, the signer statistics, the transforms,
YComposer) and the frozen stage-X code (x_data: the 6,420-word plan of run X1_p0_HFAD3, its tests, its person count;
k_data.KComposer, the composer of every X.1 run). Nothing of those files is copied; this file only adds the new arms,
the run table and the two composers.

Part Y2.1 (W34, 81 outputs, 3,000 steps; stage Y's set-up, y_cut.json, seeds, start C1_ALL_seed0 and code path)
  Six arms x 2 cuts x 3 seeds = 36 runs, named Y2_<arm>_c<A|B>_s<k>_3000. Every arm trains on the REAL clips of stage Y's
  arm `base` / `path` of the same (cut, seed) (y_data.y_plan with arm "path"), with the same training seed s and the same
  start model, so that round 1's runs Y1_base / Y1_path / Y1_real2 serve as base lines and are not run again.
    path_s05    stage Y's `path`, every borrowed difference (offset swap, shift, shape) times 0.5
    path_s20    times 2.0
    path_q25    `path` with the coin "this poor-word example is made-up" at 0.25 (stage Y: MADE_SHARE = 0.5)
    path_q75    coin 0.75
    mix         `path`, but the offset, the shift and the shape each come from their OWN draw of a donor (and, for the
                shift and the shape, their own draw of that donor's rich word)
    path_noise  `path`, plus stage Y's `noise` changes at HALF size (sd times 0.5) on top
  Random numbers (Y2Composer): the example's generator default_rng([seed, phase, i]) is stage Y's; the word, the clip and
  the coin are drawn exactly as YComposer draws them (YComposer.example_counted is not replaced). In a made-up example
  the draws are, in this order: donor d, d's rich word w, a (as stage Y's `path`: same numbers for the same example), then
    mix         a second donor and his rich word (for the shift), then a third donor (for the offset); the shape keeps
                (d, w), the draws that stage Y's `path` makes
    path_noise  the noise numbers of stage Y's `noise` (noise_const, then noise_shape: the same numbers that arm `noise`
                drew for the same example)
  then KComposer's compose / variation from the same generator. So for the same (cut, seed, example number): the word,
  the clip and the coin's number are the same in every arm and in round 1's `path`; path_s05 / path_s20 also have the
  same donor, word and every later number (only the size differs); path_q25 makes exactly the examples of `path` whose
  coin number is below 0.25 made-up (identical to `path`'s made-up example) and the ones from 0.25 to 0.5 real (their
  compose numbers then equal `path`'s for that example, since a real example draws nothing more); path_q75 adds made-up
  examples where `path` had a real one; mix and path_noise draw more numbers in a made-up example, so its compose /
  variation numbers differ from `path`'s for that example (its donor d, word w and coin are still `path`'s).
  With strength 1.0 and share 0.5 a Y2Composer makes exactly the examples of YComposer arm `path` (unit test).

Part Y2.2 (the 6,420-word model; run X1_p0_HFAD3_27658's plan, clips, seed 0, start P0_pre, 27,658 steps, tests)
  poor words  the words with exactly ONE training person in this run (x_data.people_per_word, as x1_plan's `people`
              and the decoded rows' n_train_people)
  rich words  the words with 8 or more training people in this run; the signer statistics (y_data.stats_from_clips /
              signer_stats, stage Y's rules: a signer enters with at least MIN_RICH_WORDS = 3 rich words) are measured on
              the rich words' TRAINING clips only. A clip's person = its row's person in the plan (the signer column for
              the dictionary, psl_dict; Person_XXX for W34).
              Y22_NO_STATS (Person_014) is kept out of the statistics by name (y22_stats): his 10 W34 clips are
              upside down in the pack (plan Addendum 50). They stay training clips, as in X1_p0_HFAD3.
  arms        path (stage Y's arm as it is) and noise (the control); runs Y2_big_path_HFAD3_27658, Y2_big_noise_HFAD3_27658
  made-up     ONE coin (0.5) per example of a poor word. A poor-word clip whose signer HAS statistics: exactly stage Y's
              made_up_seq. A signer WITHOUT statistics (it may be the dictionary signer): the donor's offset, shift and
              shape are added without the "minus his own offset" step (offset[d] + shift[w, d] + shape[w, d]; stage Y
              would give no offset term at all).
  Random numbers (Y22Composer): the word, the clip, compose and the variation come from default_rng([seed, phase, i])
  EXACTLY as KComposer draws them (the composer of X1_p0_HFAD3); the coin and the made-up draws (donor, word, a, noise
  numbers) come from a SECOND generator default_rng([seed, phase, i, MADE_STREAM]). So every example that is not made-up
  (all rich-word and other examples, and the poor-word examples whose coin says real) is identical to X1_p0_HFAD3's
  example of the same number, and a made-up example differs from it only in the clip's points; with the coin forced to 0
  the composer makes exactly X1_p0_HFAD3's examples (unit test against k_data.KComposer). Kinds: as KComposer
  ('single' / 'single+strong') for a real example; '<arm>:...' for a made-up one, '<arm>_nostats:...' when its signer
  has no statistics (counted by the training loop, written to settings.json).
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .b_data import ForbiddenClipError
from .compose import compose
from .d_compose import person_of_key
from .d_data import SRC_W34
from .features import to_features
from .k_data import KComposer
from .x_data import DICT_PERSON, HFAD3, HFAD_SIGNERS, X1_SEED, X1_STEPS
from .x_data import run_name as x_run_name
from .y_data import (CUTS, MADE_SHARE, MIN_RICH_WORDS, N_CH, SEEDS, WARP_MAX, YComposer, YStats, apply_delta,
                     frame_delta, made_up_seq, noise_const, noise_shape, sign_range, stats_from_clips, swap_offset,
                     with_seq)
from .y_data import STEPS as Y1_STEPS
from .y_data import check_spec as y_check_spec
from .y_data import run_name as y_run_name

PLAN = "docs/ml/PSL_SENTENCE_PLAN.md, Addenda 49 and 50"
PARTS = ("y21", "y22")

# ------------------------------------------------------------------ part Y2.1
Y21_ARMS = ("path_s05", "path_s20", "path_q25", "path_q75", "mix", "path_noise")
Y21_SPEC = {
    "path_s05": {"scale": 0.5, "share": MADE_SHARE, "mix": False, "noise": 0.0},
    "path_s20": {"scale": 2.0, "share": MADE_SHARE, "mix": False, "noise": 0.0},
    "path_q25": {"scale": 1.0, "share": 0.25, "mix": False, "noise": 0.0},
    "path_q75": {"scale": 1.0, "share": 0.75, "mix": False, "noise": 0.0},
    "mix": {"scale": 1.0, "share": MADE_SHARE, "mix": True, "noise": 0.0},
    "path_noise": {"scale": 1.0, "share": MADE_SHARE, "mix": False, "noise": 0.5},
}
Y21_STEPS = Y1_STEPS                      # 3000
Y21_BASE_ARM = "path"                     # the real clips of every Y2.1 arm = stage Y's path (= base) clips
Y1_BASELINES = ("base", "path", "real2")  # round 1's runs, reused (not run again)
N_RUNS_Y21 = len(Y21_ARMS) * len(CUTS) * len(SEEDS)          # 36

# ------------------------------------------------------------------ part Y2.2
Y22_ARMS = ("path", "noise")
Y22_STEPS = X1_STEPS                      # 27658
Y22_SEED = X1_SEED                        # 0
Y22_HELD = HFAD3                          # all three HFAD signers held out, as X1_p0_HFAD3
Y22_X_ARM = "p0"                          # start P0_pre
Y22_SHARE = MADE_SHARE                    # 0.5
POOR_PEOPLE = 1
RICH_MIN_PEOPLE = 8
Y22_NO_STATS = ("Person_014",)            # upside down in the W34 pack (Addendum 50): no statistics, never a donor
MADE_STREAM = 1                          # the second generator: default_rng([seed, phase, i, MADE_STREAM])
X_BASE_RUN = x_run_name("x1", Y22_X_ARM, Y22_HELD, Y22_STEPS)     # X1_p0_HFAD3_27658
N_RUNS_Y22 = len(Y22_ARMS)                                         # 2
N_RUNS = N_RUNS_Y21 + N_RUNS_Y22                                   # 38
HELP_POINTS = 3.0


# ------------------------------------------------------------------ the runs
def check_spec(part: str, arm, cut=None, seed=None) -> None:
    """Raises ValueError for a combination that is not a stage-Y2 run."""
    if part == "y21":
        if str(arm) not in Y21_ARMS:
            raise ValueError(f"y21: arm {arm!r} not in {Y21_ARMS}")
        y_check_spec(Y21_BASE_ARM, cut, seed)          # stage Y's cut / seed rules
        return
    if part == "y22":
        if str(arm) not in Y22_ARMS:
            raise ValueError(f"y22: arm {arm!r} not in {Y22_ARMS}")
        if cut is not None or seed is not None:
            raise ValueError("y22 runs have no cut and no seed choice (seed 0, held out HFAD3)")
        return
    raise ValueError(f"unknown part {part!r}; known {PARTS}")


def run_name(part: str, arm, cut=None, seed=None, steps: int | None = None) -> str:
    if part == "y21":
        return f"Y2_{arm}_c{cut}_s{int(seed)}_{int(Y21_STEPS if steps is None else steps)}"
    if part == "y22":
        return f"Y2_big_{arm}_{Y22_HELD}_{int(Y22_STEPS if steps is None else steps)}"
    raise ValueError(f"unknown part {part!r}")


def all_runs(y21_steps: int = Y21_STEPS, y22_steps: int = Y22_STEPS, part: str | None = None) -> list[tuple]:
    """The runs in grid order: Y2.1 seed by seed, cut A then B, the 6 arms side by side (a cut-off session leaves whole
    (cut, seed) groups); then Y2.2 path, noise. (part, arm, cut, seed, steps); Y2.2: cut = seed = None."""
    out = []
    if part in (None, "y21"):
        out += [("y21", arm, cut, s, int(y21_steps)) for s in SEEDS for cut in CUTS for arm in Y21_ARMS]
    if part in (None, "y22"):
        out += [("y22", arm, None, None, int(y22_steps)) for arm in Y22_ARMS]
    return out


def run_seed(part: str, arm, cut=None, seed=None) -> int:
    """y21: s (stage Y's training seed of the (cut, s) pair); y22: 0 (X1_p0_HFAD3's)."""
    return int(seed) if part == "y21" else Y22_SEED


def y1_name(arm: str, cut: str, seed, steps: int = Y1_STEPS) -> str:
    """The name of round 1's run of (arm, cut, seed): a base line of Y2.1."""
    return y_run_name(arm, cut, seed, steps)


# ------------------------------------------------------------------ the borrowed differences (pure)
def borrowed_parts(stats: YStats, s0: str, d_off: str, d_sh: str, w_sh: str, d_shape: str, w_shape: str,
                   own_missing: str = "zero") -> tuple[np.ndarray, np.ndarray | None]:
    """(constant (51, 2) without NaN, shape (L, 51, 2) with NaN = no change, or None) of a made-up signer:
      constant = offset swap (offset[d_off] - offset[s0]; NaN -> no change) + shift[w_sh, d_sh] (NaN -> no change)
      shape    = shape[w_shape, d_shape]
    The same expressions as y_data.made_up_seq for arm `path` (with d_off = d_sh = d_shape, w_sh = w_shape).
    s0 WITHOUT statistics: own_missing 'zero' = stage Y (no offset term at all); 'donor' = Y2.2 (offset[d_off] without
    the "minus his own offset" step; NaN -> no change)."""
    if s0 in stats.offset or own_missing == "zero":
        const = np.nan_to_num(swap_offset(stats, s0, d_off))
    elif own_missing == "donor":
        const = np.nan_to_num(np.asarray(stats.offset.get(d_off, np.full((N_CH, 2), np.nan)), dtype=np.float64))
    else:
        raise ValueError(f"own_missing {own_missing!r}")
    const = const + np.nan_to_num(stats.shift.get((w_sh, d_sh), np.full((N_CH, 2), np.nan)))
    return const, stats.shape.get((w_shape, d_shape))


def made_up_points(seq, a: int, b: int, const: np.ndarray, shape: np.ndarray | None, scale: float = 1.0,
                   noise: tuple | None = None, noise_scale: float = 0.0):
    """The made-up points: (const, shape) times `scale` (every borrowed difference), plus noise_scale times stage Y's
    noise (noise = (noise_const, noise_shape) already drawn) when given; then y_data.frame_delta / apply_delta."""
    c = const * scale
    s = None if shape is None else shape * scale
    if noise is not None:
        nc, ns = noise
        c = c + noise_scale * nc
        s = (np.zeros_like(ns) if s is None else np.nan_to_num(s)) + noise_scale * ns
    return apply_delta(seq, frame_delta(len(seq), a, b, c, s))


# ------------------------------------------------------------------ Y2.1's examples
class Y2Composer(YComposer):
    """Stage Y2.1: YComposer with arm `path` (the draws of the word, the clip and the coin unchanged), with the share of
    the arm and its own made-up signer (see the module text). scale / share override the arm's (TESTS: strength 1.0 and
    share 0.5 must give YComposer's `path`). kind '<y2 arm>:single[+strong]' for a made-up example."""

    def __init__(self, clips_by_token: dict[str, list], tokens: Sequence[str], max_len: int, seed: int,
                 forbidden_keys: Iterable[str] = (), y2_arm: str = "path_s05", poor_words: Iterable[str] = (),
                 stats: YStats | None = None, person_of=person_of_key, scale: float | None = None,
                 share: float | None = None):
        if y2_arm not in Y21_ARMS:
            raise ValueError(f"arm {y2_arm!r} not in {Y21_ARMS}")
        spec = dict(Y21_SPEC[y2_arm])
        if scale is not None:
            spec["scale"] = float(scale)
        if share is not None:
            spec["share"] = float(share)
        super().__init__(clips_by_token, tokens, max_len, seed, forbidden_keys, arm=Y21_BASE_ARM,
                         poor_words=poor_words, stats=stats, share=spec["share"], person_of=person_of)
        self.y2_arm, self.scale, self.mix, self.noise_scale = y2_arm, float(spec["scale"]), bool(spec["mix"]), \
            float(spec["noise"])

    def made_up(self, c, rng: np.random.Generator):
        s0 = self.person_of(c.key)
        ds = self.donors(s0)
        d = ds[int(rng.integers(len(ds)))]
        ws = self.stats.donor_words[d]
        w = ws[int(rng.integers(len(ws)))]
        amp = float(rng.uniform(-WARP_MAX, WARP_MAX))
        a, b = sign_range(c)
        d_off, d_sh, w_sh = d, d, w
        if self.mix:
            d_sh = ds[int(rng.integers(len(ds)))]
            ws2 = self.stats.donor_words[d_sh]
            w_sh = ws2[int(rng.integers(len(ws2)))]
            d_off = ds[int(rng.integers(len(ds)))]
        const, shape = borrowed_parts(self.stats, s0, d_off, d_sh, w_sh, d, w, own_missing="zero")
        noise = None
        if self.noise_scale:
            noise = (noise_const(rng, self.stats.sizes), noise_shape(rng, self.stats.sizes))
        seq = made_up_points(c.seq, a, b, const, shape, self.scale, noise, self.noise_scale)
        return with_seq(c, seq), {"s0": s0, "donor": d, "word": w, "a": amp, "offset_donor": d_off,
                                  "shift_donor": d_sh, "shift_word": w_sh, "shape_donor": d, "shape_word": w}

    def example_counted(self, i: int, phase: int = 0):
        f, toks, kind, k = super().example_counted(i, phase)
        if kind.startswith(Y21_BASE_ARM + ":"):
            kind = self.y2_arm + kind[len(Y21_BASE_ARM):]
        return f, toks, kind, k


# ------------------------------------------------------------------ Y2.2: poor / rich words and counts (no points)
def y22_words(people: dict[str, int]) -> tuple[list[str], list[str]]:
    """(poor words: exactly POOR_PEOPLE training person, rich words: RICH_MIN_PEOPLE or more), both sorted."""
    poor = sorted(w for w, n in people.items() if int(n) == POOR_PEOPLE)
    rich = sorted(w for w, n in people.items() if int(n) >= RICH_MIN_PEOPLE)
    return poor, rich


def person_map(plan: dict) -> dict[str, str]:
    """clip key -> person of the plan's training rows (x_data.own_word_clips: the signer column for the stage-B pack,
    Person_XXX for W34). Raises ValueError when a W34 person and a stage-B signer have the same name (the statistics
    would join two people that people_per_word keeps apart)."""
    pm, w34, pts = {}, set(), set()
    for r in plan["train"]:
        pm[r["key"]] = r["person"]
        (w34 if r["source"] == SRC_W34 else pts).add(r["person"])
    if w34 & pts:
        raise ValueError(f"a W34 person and a stage-B signer share a name: {sorted(w34 & pts)[:3]}")
    return pm


def y22_counts(plan: dict) -> dict:
    """The counts of Y2.2 from an x1 plan (no points): poor / rich words, their training clips, the signers who will
    have statistics (rich-word clips of >= MIN_RICH_WORDS rich words, as y_data.signer_stats), whether the dictionary
    signer is one of them, and the poor-word clips (and poor words) whose signer has none."""
    poor, rich = y22_words(plan["people"])
    pset, rset = set(poor), set(rich)
    rich_words_of: dict[str, set] = {}
    poor_clips_of: dict[str, int] = {}
    n_poor = n_rich = 0
    for r in plan["train"]:
        if r["token"] in rset:
            n_rich += 1
            rich_words_of.setdefault(r["person"], set()).add(r["token"])
        elif r["token"] in pset:
            n_poor += 1
            poor_clips_of[r["person"]] = poor_clips_of.get(r["person"], 0) + 1
    with_stats = sorted(p for p, ws in rich_words_of.items()
                        if len(ws) >= MIN_RICH_WORDS and p not in Y22_NO_STATS)
    poor_person = {}
    for r in plan["train"]:
        if r["token"] in pset:
            poor_person[r["token"]] = r["person"]
    return {"poor_words": len(poor), "rich_words": len(rich), "training_clips": len(plan["train"]),
            "poor_word_training_clips": n_poor, "rich_word_training_clips": n_rich,
            "signers_with_rich_clips": len(rich_words_of),
            "signers_with_statistics": len(with_stats), "signers_with_statistics_list": with_stats,
            "left_out_of_statistics": {p: len(ws) for p, ws in sorted(rich_words_of.items()) if p not in with_stats},
            "dict_signer": DICT_PERSON, "dict_signer_has_statistics": DICT_PERSON in with_stats,
            "dict_signer_rich_words": len(rich_words_of.get(DICT_PERSON, ())),
            "poor_word_clips_by_signer": dict(sorted(poor_clips_of.items())),
            "poor_word_clips_signer_without_statistics": sum(n for p, n in poor_clips_of.items() if p not in with_stats),
            "poor_words_signer_without_statistics": sum(1 for p in poor_person.values() if p not in with_stats),
            "kept_out_of_statistics_by_name": {p: len(rich_words_of[p]) for p in Y22_NO_STATS if p in rich_words_of},
            "min_rich_words": MIN_RICH_WORDS, "poor_people": POOR_PEOPLE, "rich_min_people": RICH_MIN_PEOPLE}


def y22_stats(clips_by_word: dict, rich_words: Iterable[str], person_of=person_of_key) -> YStats:
    """Y2.2's signer statistics: y_data.stats_from_clips on the rich words' training clips WITHOUT the clips of
    Y22_NO_STATS (they enter no word mean and give no donor). The clips themselves are not changed."""
    rset = set(rich_words)
    kept = {w: [c for c in cs if person_of(c.key) not in Y22_NO_STATS] for w, cs in clips_by_word.items() if w in rset}
    stats = stats_from_clips(kept, rset, person_of=person_of)
    if set(stats.persons) & set(Y22_NO_STATS):
        raise ForbiddenClipError(f"{sorted(set(stats.persons) & set(Y22_NO_STATS))} has statistics")
    return stats


# ------------------------------------------------------------------ Y2.2's examples
class Y22Composer(KComposer):
    """Stage Y2.2: KComposer (the composer of X1_p0_HFAD3) unchanged for the word, the clip, compose and the variation
    (generator default_rng([seed, phase, i])); for a POOR word one coin (share) from a second generator
    default_rng([seed, phase, i, MADE_STREAM]): the real clip, or a made-up version (donor evenly among the OTHER
    signers with statistics, one of his rich words evenly, a, then the noise numbers for `noise`; all from the second
    generator). See the module text. Raises ForbiddenClipError for a forbidden clip or statistics that hold a poor word
    or a held-out HFAD signer."""

    def __init__(self, clips_by_token: dict[str, list], tokens: Sequence[str], max_len: int, seed: int,
                 forbidden_keys: Iterable[str] = (), arm: str = "path", poor_words: Iterable[str] = (),
                 stats: YStats | None = None, person_of=person_of_key, share: float = Y22_SHARE):
        super().__init__(clips_by_token, tokens, max_len, seed, forbidden_keys)
        if arm not in Y22_ARMS:
            raise ValueError(f"arm {arm!r} not in {Y22_ARMS}")
        if stats is None or len(stats.persons) < 2:
            raise ValueError(f"arm {arm} needs signer statistics of at least two signers")
        self.arm, self.poor, self.stats, self.person_of, self.share = arm, set(poor_words), stats, person_of, float(share)
        if self.poor & set(stats.words):
            raise ForbiddenClipError(f"the statistics hold poor words: {sorted(self.poor & set(stats.words))[:3]}")
        if set(stats.persons) & set(HFAD_SIGNERS):
            raise ForbiddenClipError(f"a held-out HFAD signer has statistics: {sorted(set(stats.persons) & set(HFAD_SIGNERS))}")
        if not self.poor <= set(self.clips):
            raise ValueError(f"poor words without a training clip: {sorted(self.poor - set(self.clips))[:3]}")

    def has_stats(self, s0: str) -> bool:
        return s0 in self.stats.offset

    def made_up(self, c, rng: np.random.Generator):
        s0 = self.person_of(c.key)
        ds = [p for p in self.stats.persons if p != s0]
        d = ds[int(rng.integers(len(ds)))]
        ws = self.stats.donor_words[d]
        w = ws[int(rng.integers(len(ws)))]
        amp = float(rng.uniform(-WARP_MAX, WARP_MAX))
        a, b = sign_range(c)
        if self.arm == "noise":
            seq = made_up_seq(c.seq, a, b, "noise", self.stats, s0, d, w, amp, rng)
        else:
            const, shape = borrowed_parts(self.stats, s0, d, d, w, d, w, own_missing="donor")
            seq = made_up_points(c.seq, a, b, const, shape)
        return with_seq(c, seq), {"s0": s0, "donor": d, "word": w, "a": amp, "s0_has_statistics": self.has_stats(s0)}

    def example_counted(self, i: int, phase: int = 0):
        rng = np.random.default_rng([self.seed, phase, int(i)])
        mrng = np.random.default_rng([self.seed, phase, int(i), MADE_STREAM])
        for k in range(self.MAX_TRIES):
            t = self.single_tokens[int(rng.integers(len(self.single_tokens)))]
            cl = self.clips[t]
            c = cl[int(rng.integers(len(cl)))]
            src = None
            if t in self.poor and mrng.random() < self.share:
                c, info = self.made_up(c, mrng)
                src = self.arm if info["s0_has_statistics"] else f"{self.arm}_nostats"
            seq = compose([c], "tight_smooth", rng, self.cfg, {c.key: None})
            kind = "single"
            if rng.random() < self.strong_share:
                seq = self.strong_variation(rng, seq)
                kind = "single+strong"
            if 2 <= len(seq) <= self.max_len:
                return to_features(seq), [t], (kind if src is None else f"{src}:{kind}"), k
        raise RuntimeError(f"no example of at most {self.max_len} frames in {self.MAX_TRIES} tries")


def made_up_counts(kinds: dict[str, int], arm: str) -> dict:
    """From the training loop's example kinds: examples, made-up examples, made-up of a signer without statistics."""
    n = sum(kinds.values())
    made = sum(v for k, v in kinds.items() if k.split(":")[0] in (arm, f"{arm}_nostats"))
    nost = sum(v for k, v in kinds.items() if k.split(":")[0] == f"{arm}_nostats")
    return {"examples": n, "made_up_examples": made, "made_up_examples_signer_without_statistics": nost,
            "made_up_share_of_examples": made / max(1, n)}
