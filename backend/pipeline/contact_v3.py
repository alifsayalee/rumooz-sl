"""
EXPERIMENT (v3): the two hands must not pass through each other.

MediaPipe's 3D points put both palms at almost the same spot when the signer's hands touch (it does
not know hands have thickness), so the avatar's hands overlap. This file post-processes a clip:

  1. forward kinematics: where every avatar joint is, per frame
  2. contact check (v3.1): each hand is a palm slab (2.4 cm thick) plus finger capsules (1.6 cm);
     a collision is a point of one hand inside the other hand's volume, or just through its palm
     (the side a hand approaches from is kept, e.g. the "plane" stays ON the "runway")
  3. push apart: move the two wrists apart along that palm's normal by just enough, smoothed over
     time, and re-solve the arms with 2-bone IK (same elbow bend direction, hand orientation kept)

Delete this file (with the other *_v2 / *_v3 files) to undo the experiment.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from retarget import FINGERS, q_between, q_frame, qinv, qmul, qnorm, qrot, twist, unit  # noqa: E402
import retarget_v2 as v2  # noqa: E402

I = np.array([0, 0, 0, 1.0])
# hand volume model (v3.1): palm = slab, fingers = capsules
NEAR = 0.20            # m: only check frames where the palms are closer than this
PALM_HALF = 0.045      # m: half length / half width of the palm slab
PALM_HALF_THICK = 0.012  # m: half thickness of the palm (and radius of palm test points)
FINGER_R = 0.008       # m: finger radius
PASS_DEPTH = 0.035     # m: a point this far behind a palm (inside its outline) has passed through it
SMOOTH = 2.0           # frames: gaussian smoothing of the push
ITER = 8
DILATE = 2             # frames: spread each new push to neighbours before smoothing (keeps the peak)
MAX_PUSH = 0.05        # m: never move a wrist further than this (bigger = the data is wrong, leave it)

class Body:
    def __init__(self, rest_pose_file=config.REST_POSE_FILE):
        self.P = {k: np.array(v) for k, v in json.loads(Path(rest_pose_file).read_text())["positions"].items()}
        par = {"spine": "hips", "chest": "spine", "upperChest": "chest", "neck": "upperChest", "head": "neck"}
        for s in ("left", "right"):
            par[f"{s}Shoulder"] = "upperChest"
            par[f"{s}UpperArm"] = f"{s}Shoulder"
            par[f"{s}LowerArm"] = f"{s}UpperArm"
            par[f"{s}Hand"] = f"{s}LowerArm"
            for f, segs in FINGERS.items():
                prev = f"{s}Hand"
                for seg, _, _ in segs:
                    par[f"{s}{f}{seg}"] = prev
                    prev = f"{s}{f}{seg}"
        self.parent = par
        order = ["hips"]
        while len(order) < len(par) + 1:
            for k, v in par.items():
                if k not in order and v in order:
                    order.append(k)
        self.order = order
        d = lambda a, b: self.P[b] - self.P[a]  # noqa: E731
        self.L1 = {s: np.linalg.norm(d(f"{s}UpperArm", f"{s}LowerArm")) for s in ("left", "right")}
        self.L2 = {s: np.linalg.norm(d(f"{s}LowerArm", f"{s}Hand")) for s in ("left", "right")}
        self.r_ua = {s: unit(d(f"{s}UpperArm", f"{s}LowerArm")) for s in ("left", "right")}
        self.r_la = {s: unit(d(f"{s}LowerArm", f"{s}Hand")) for s in ("left", "right")}
        self.r_hand = {s: unit(d(f"{s}Hand", f"{s}MiddleProximal")) for s in ("left", "right")}

    def fk(self, T, i):
        X, R = {"hips": self.P["hips"]}, {"hips": I}
        for b in self.order[1:]:
            p = self.parent[b]
            q = T[b][i] if b in T else I
            X[b] = X[p] + qrot(R[p], self.P[b] - self.P[p]) if b in self.P and p in self.P else X[p]
            R[b] = qmul(R[p], q)
        return X, R


def palm_centre(X, s):
    return 0.5 * X[f"{s}Hand"] + 0.25 * (X[f"{s}IndexProximal"] + X[f"{s}LittleProximal"])


def palm_normal(R, s):
    return qrot(R[f"{s}Hand"], np.array([0, -1.0, 0]))      # palms face down in the rest pose


def _tip(X, s, f):
    a, b = X[f"{s}{f}Intermediate" if f != "Thumb" else f"{s}ThumbProximal"], X[f"{s}{f}Distal"]
    return b + 0.9 * (b - a)


def hand_points(X, s):
    """(points, radius) that sample hand s: palm points and finger joints / tips."""
    pts = [X[f"{s}Hand"], palm_centre(X, s)] + [X[f"{s}{f}Proximal"] for f in ("Index", "Middle", "Ring", "Little")]
    rad = [PALM_HALF_THICK] * len(pts)
    for f in ("Index", "Middle", "Ring", "Little"):
        pts += [X[f"{s}{f}Intermediate"], X[f"{s}{f}Distal"], _tip(X, s, f)]
    pts += [X[f"{s}ThumbProximal"], X[f"{s}ThumbDistal"], _tip(X, s, "Thumb")]
    rad += [FINGER_R] * (len(pts) - len(rad))
    return np.array(pts), np.array(rad)


def finger_segments(X, s):
    segs = []
    for f in ("Index", "Middle", "Ring", "Little"):
        j = [X[f"{s}{f}{g}"] for g in ("Proximal", "Intermediate", "Distal")] + [_tip(X, s, f)]
        segs += list(zip(j[:-1], j[1:]))
    j = [X[f"{s}Thumb{g}"] for g in ("Metacarpal", "Proximal", "Distal")] + [_tip(X, s, "Thumb")]
    segs += list(zip(j[:-1], j[1:]))
    return segs


def penetration(X, R, a, b, sigma):
    """Deepest point of hand a inside hand b's volume (m) and the direction to push hand a.
    Palm: a slab; a point inside it, or just through it (within PASS_DEPTH, inside the outline),
    is pushed out on side sigma (the side hand a approached from). Fingers: capsules, pushed radially."""
    pts, rad = hand_points(X, a)
    c, n = palm_centre(X, b), palm_normal(R, b)
    ax = X[f"{b}MiddleProximal"] - X[f"{b}Hand"]
    ax = unit(ax - np.dot(ax, n) * n)
    ac = np.cross(n, ax)
    best, vec = 0.0, np.zeros(3)
    rel = pts - c
    d, u, v = rel @ n * sigma, rel @ ax, rel @ ac
    lim = PALM_HALF_THICK + rad
    inside = (np.abs(u) < PALM_HALF + rad) & (np.abs(v) < PALM_HALF + rad) & (d < lim) & (d > -PASS_DEPTH)
    if inside.any():
        dep = np.where(inside, lim - d, 0.0)
        k = int(np.argmax(dep))
        best, vec = float(dep[k]), n * sigma
    for q0, q1 in finger_segments(X, b):
        seg = q1 - q0
        t = np.clip(((pts - q0) @ seg) / max(np.dot(seg, seg), 1e-12), 0, 1)
        cp = q0 + np.outer(t, seg)
        dist = np.linalg.norm(pts - cp, axis=1)
        dep = FINGER_R + rad - dist
        k = int(np.argmax(dep))
        if dep[k] > best:
            best = float(dep[k])
            vec = unit(pts[k] - cp[k]) if dist[k] > 1e-5 else n * sigma
    return best, vec


def side_cost(X, R, a, b, sigma):
    """How far (m) hand a would have to move so that all its points over hand b's palm outline are
    on side sigma of that palm. Unlike penetration() this counts points at any depth, so it can
    compare the two sides fairly."""
    pts, rad = hand_points(X, a)
    c, n = palm_centre(X, b), palm_normal(R, b)
    ax = X[f"{b}MiddleProximal"] - X[f"{b}Hand"]
    ax = unit(ax - np.dot(ax, n) * n)
    ac = np.cross(n, ax)
    rel = pts - c
    d, u, v = rel @ n * sigma, rel @ ax, rel @ ac
    over = (np.abs(u) < PALM_HALF + rad) & (np.abs(v) < PALM_HALF + rad)
    need = np.where(over, PALM_HALF_THICK + rad - d, 0.0).clip(0)
    return float(need.max()) if over.any() else 0.0


def gauss_rows(x, sigma):
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(x.shape[1])], axis=1)


def dilate_rows(off, r):
    """Each frame takes the largest push (per hand) found within +-r frames."""
    n = len(off)
    out = off.copy()
    mag = np.linalg.norm(off, axis=2)
    for i in range(n):
        lo, hi = max(0, i - r), min(n, i + r + 1)
        for h in range(off.shape[1]):
            k = lo + int(np.argmax(mag[lo:hi, h]))
            if mag[k, h] > mag[i, h]:
                out[i, h] = off[k, h]
    return out


def solve_arm(body, T, i, s, target, X, R, prev_bend):
    """2-bone IK: put the wrist of side s at target; keep elbow bend direction and hand orientation."""
    S, E0 = X[f"{s}UpperArm"], X[f"{s}LowerArm"]
    L1, L2 = body.L1[s], body.L2[s]
    v = target - S
    dist = np.clip(np.linalg.norm(v), abs(L1 - L2) + 1e-3, L1 + L2 - 1e-4)
    vh = unit(v)
    pole = E0 - S
    pole = pole - np.dot(pole, vh) * vh
    pole = unit(pole) if np.linalg.norm(pole) > 1e-6 else prev_bend
    a = (L1 ** 2 - L2 ** 2 + dist ** 2) / (2 * dist)
    h = np.sqrt(max(L1 ** 2 - a ** 2, 0.0))
    E = S + vh * a + pole * h
    W = S + vh * dist
    ua = unit(E - S)
    fore = W - E
    bend = fore - np.dot(fore, ua) * ua
    bend = unit(bend) if np.linalg.norm(bend) > 0.05 * np.linalg.norm(fore) else prev_bend
    w_ua = q_frame(body.r_ua[s], np.array([0, 0, 1.0]), ua, bend)
    T[f"{s}UpperArm"][i] = qnorm(qmul(qinv(R[f"{s}Shoulder"]), w_ua))
    r_la = body.r_la[s]
    w_la = qmul(q_between(qrot(w_ua, r_la), fore), w_ua)
    w_hand = R[f"{s}Hand"]                                      # keep where the palm faces
    rel = qmul(qinv(w_la), w_hand)
    lo, hi = np.radians(v2.TWIST_RANGE[s])
    ang = np.clip(v2.to_range(v2.twist_angle(rel, r_la), lo, hi), lo, hi)
    w_la = qmul(w_la, v2.axis_angle_q(r_la, ang))
    T[f"{s}LowerArm"][i] = qnorm(qmul(qinv(w_ua), w_la))
    T[f"{s}Hand"][i] = v2.limit(qmul(qinv(w_la), w_hand), body.r_hand[s], v2.LIMITS["Hand"])
    return bend


def contact_report(body, T, n, sides):
    pens = np.zeros(n)
    for i in range(n):
        X, R = body.fk(T, i)
        if np.linalg.norm(palm_centre(X, "left") - palm_centre(X, "right")) < NEAR:
            pens[i] = max(penetration(X, R, "right", "left", sides[i][0])[0],
                          penetration(X, R, "left", "right", sides[i][1])[0])
    return pens


def decide_sides(body, T, n):
    """Per frame: which side of the other palm each hand should stay on (+1 palm side, -1 back).
    Fixed per contact episode, choosing the side that needs the smaller total push over the episode
    (the least intrusive correction); on a tie, the side the hand is on for most of the episode."""
    near = np.zeros(n, bool)
    cost = np.zeros((n, 2, 2))            # frame, pair (R in L, L in R), side (+1, -1)
    rel = np.zeros((n, 2))
    for i in range(n):
        X, R = body.fk(T, i)
        pl, pr = palm_centre(X, "left"), palm_centre(X, "right")
        near[i] = np.linalg.norm(pl - pr) < NEAR
        rel[i] = np.dot(pr - pl, palm_normal(R, "left")), np.dot(pl - pr, palm_normal(R, "right"))
        if near[i]:
            for k, (a, b) in enumerate((("right", "left"), ("left", "right"))):
                for j, sg in enumerate((1.0, -1.0)):
                    cost[i, k, j] = side_cost(X, R, a, b, sg)
    sides = [(1.0, 1.0)] * n
    m = np.concatenate([[False], near, [False]]).astype(int)
    for a, e in zip(np.where(np.diff(m) == 1)[0], np.where(np.diff(m) == -1)[0]):
        pick = []
        for k in range(2):
            cp, cm = cost[a:e, k, 0].sum(), cost[a:e, k, 1].sum()
            if abs(cp - cm) > 1e-4:
                pick.append(1.0 if cp < cm else -1.0)
            else:
                pick.append(1.0 if np.median(rel[a:e, k]) >= 0 else -1.0)
        for i in range(a, e):
            sides[i] = tuple(pick)
    return sides, near


def resolve(clip):
    """Returns a new clip whose hands do not pass through each other, plus a small report."""
    body = Body()
    n = clip["frames"]
    T = {b: np.array(v).reshape(-1, 4) for b, v in clip["tracks"].items()}
    for b in body.order[1:]:
        T.setdefault(b, np.tile(I, (n, 1)))
    T0 = {b: v.copy() for b, v in T.items()}
    sides, near = decide_sides(body, T0, n)
    before = contact_report(body, T0, n, sides)

    W0 = np.zeros((n, 2, 3))
    for i in range(n):
        X, _ = body.fk(T0, i)
        W0[i] = X["leftHand"], X["rightHand"]
    off = np.zeros((n, 2, 3))
    for _ in range(ITER):
        T = {b: v.copy() for b, v in T0.items()}
        bend = {"left": np.array([0, 0, 1.0]), "right": np.array([0, 0, 1.0])}
        push = np.zeros((n, 2, 3))
        for i in range(n):
            if np.abs(off[i]).max() > 1e-4:
                X, R = body.fk(T, i)
                for si, s in ((0, "left"), (1, "right")):
                    bend[s] = solve_arm(body, T, i, s, W0[i, si] + off[i, si], X, R, bend[s])
            if near[i] or np.abs(off[i]).max() > 1e-4:
                X, R = body.fk(T, i)
                if np.linalg.norm(palm_centre(X, "left") - palm_centre(X, "right")) < NEAR:
                    p, d = penetration(X, R, "right", "left", sides[i][0])   # right through left palm
                    push[i, 1] += 0.5 * p * d
                    push[i, 0] -= 0.5 * p * d
                    p, d = penetration(X, R, "left", "right", sides[i][1])   # left through right palm
                    push[i, 0] += 0.5 * p * d
                    push[i, 1] -= 0.5 * p * d
        if np.abs(push).max() < 1e-4:
            break
        step = gauss_rows(dilate_rows(push, DILATE).reshape(n, 6), SMOOTH).reshape(n, 2, 3)
        off = off + step * 1.15                                 # small overshoot converges faster
        mag = np.linalg.norm(off, axis=2, keepdims=True)
        off = np.where(mag > MAX_PUSH, off * MAX_PUSH / np.maximum(mag, 1e-9), off)

    after = contact_report(body, T, n, sides)
    out = dict(clip)
    keep = set(clip["tracks"]) | {f"{s}{b}" for s in ("left", "right") for b in ("UpperArm", "LowerArm", "Hand")}
    out["tracks"] = {b: [round(float(x), 4) for x in v2.align_signs(T[b]).reshape(-1)] for b in T if b in keep}
    rep = {"close_frames": int(near.sum()),
           "max_overlap_cm": {"before": round(100 * before.max(), 1), "after": round(100 * after.max(), 1)},
           "frames_overlapping_over_5mm": {"before": int((before > 0.005).sum()), "after": int((after > 0.005).sum())},
           "max_wrist_push_cm": round(100 * float(np.linalg.norm(off, axis=2).max()), 1)}
    out["experiment"] = {**clip.get("experiment", {}), "name": "v3", "contact": rep}
    return out, rep
