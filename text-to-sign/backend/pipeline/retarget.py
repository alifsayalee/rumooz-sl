"""
Step 3 of the pipeline: clean landmarks -> VRM bone rotations (the animation clip).

Coordinate systems
  MediaPipe world : x = image right, y = image DOWN, z = AWAY from camera (metres)
  VRM 1.0 model   : X = character's left, Y = up, Z = character's front
  The signer faces the camera and the video is not mirrored, so
      VRM = (x, -y, -z)  (a proper rotation, no mirroring)

Output rotations are for three-vrm's *normalized* humanoid bones: in rest pose
(T-pose) every bone has identity rotation and its local axes equal the model
axes. So for each bone we compute a WORLD rotation that turns the rest-pose bone
direction into the measured direction, then convert it to a LOCAL rotation:
    local = inverse(parent_world) * world

Quaternions are stored as [x, y, z, w] (same order as three.js).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

LEFT, RIGHT = 0, 1
MP2VRM = np.array([1.0, -1.0, -1.0])

# MediaPipe hand landmark chains: bone name suffix -> (from joint, to joint)
FINGERS = {
    "Thumb": [("Metacarpal", 1, 2), ("Proximal", 2, 3), ("Distal", 3, 4)],
    "Index": [("Proximal", 5, 6), ("Intermediate", 6, 7), ("Distal", 7, 8)],
    "Middle": [("Proximal", 9, 10), ("Intermediate", 10, 11), ("Distal", 11, 12)],
    "Ring": [("Proximal", 13, 14), ("Intermediate", 14, 15), ("Distal", 15, 16)],
    "Little": [("Proximal", 17, 18), ("Intermediate", 18, 19), ("Distal", 19, 20)],
}

BONE_ORDER = (["spine", "chest", "upperChest", "neck", "head"] +
              [f"{s}{b}" for s in ("left", "right") for b in ("UpperArm", "LowerArm", "Hand")] +
              [f"{s}{f}{seg}" for s in ("left", "right") for f, segs in FINGERS.items() for seg, _, _ in segs])


# --------------------------------------------------------------------------- quaternion math
def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def qinv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def qrot(q, v):
    return qmul(qmul(q, np.append(v, 0.0)), qinv(q))[:3]


def qnorm(q):
    q = q / np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def qslerp(a, b, t):
    d = np.dot(a, b)
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        return qnorm(a + t * (b - a))
    th = np.arccos(d)
    return (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def q_between(a, b):
    """Shortest rotation taking direction a to direction b."""
    a, b = unit(a), unit(b)
    c = np.cross(a, b)
    d = np.dot(a, b)
    if d < -0.999999:  # opposite: rotate 180 deg about any perpendicular axis
        axis = unit(np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0]))
        return np.append(axis, 0.0)
    return qnorm(np.append(c, 1.0 + d))


def mat_to_q(m):
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    return qnorm(np.array(q))


def basis(a, s):
    """Orthonormal basis (columns) from a primary axis a and a secondary hint s."""
    a = unit(a)
    s = unit(s - np.dot(s, a) * a)
    return np.stack([a, s, np.cross(a, s)], axis=1)


def q_frame(a0, s0, a, s):
    """Rotation taking rest frame (a0, s0) onto target frame (a, s)."""
    return mat_to_q(basis(a, s) @ basis(a0, s0).T)


def twist(q, axis):
    """Twist part of q around axis (swing-twist decomposition)."""
    p = np.dot(q[:3], axis) * axis
    t = np.append(p, q[3])
    n = np.linalg.norm(t)
    return np.array([0, 0, 0, 1.0]) if n < 1e-9 else qnorm(t / n)


# --------------------------------------------------------------------------- retargeting
class Retargeter:
    def __init__(self, rest_pose_file=config.REST_POSE_FILE):
        rp = json.loads(Path(rest_pose_file).read_text())["positions"]
        self.p = {k: np.array(v) for k, v in rp.items()}
        d = lambda a, b: unit(self.p[b] - self.p[a])  # noqa: E731
        self.rest = {}
        for s in ("left", "right"):
            self.rest[f"{s}UpperArm"] = d(f"{s}UpperArm", f"{s}LowerArm")
            self.rest[f"{s}LowerArm"] = d(f"{s}LowerArm", f"{s}Hand")
            self.rest[f"{s}Hand"] = d(f"{s}Hand", f"{s}MiddleProximal")
            self.rest[f"{s}HandAcross"] = d(f"{s}LittleProximal", f"{s}IndexProximal")
            for f, segs in FINGERS.items():
                names = [seg for seg, _, _ in segs]
                for k, seg in enumerate(names):
                    if k + 1 < len(names):      # direction towards the next joint
                        self.rest[f"{s}{f}{seg}"] = d(f"{s}{f}{seg}", f"{s}{f}{names[k + 1]}")
                    else:                        # distal: same direction as the previous segment
                        self.rest[f"{s}{f}{seg}"] = d(f"{s}{f}{names[k - 1]}", f"{s}{f}{seg}")
        self.prev_bend = {"left": None, "right": None}

    def frame(self, pose_w, hands_w, face_m):
        """One frame -> {bone: local quaternion}. Inputs in MediaPipe world coords."""
        I = np.array([0, 0, 0, 1.0])
        P = pose_w[:, :3] * MP2VRM
        vis = pose_w[:, 3]
        local, world = {}, {}

        # ---- torso: shoulder line + (if hips visible) spine direction
        x_t = P[11] - P[12]
        up = np.array([0, 1.0, 0])
        if np.nanmin(vis[[23, 24]]) > 0.5:
            up = unit((P[11] + P[12]) / 2 - (P[23] + P[24]) / 2)
        q_t = q_frame(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), x_t, up) if not np.isnan(x_t).any() else I
        half = qslerp(I, q_t, 0.5)
        local["spine"], local["chest"], local["upperChest"] = half, half, I
        world["upperChest"] = qmul(half, half)

        # ---- head (face transform if available, else ears + nose from pose)
        q_head = None
        if face_m is not None and not np.isnan(face_m).any():
            q_head = mat_to_q(basis(face_m[:3, 0], face_m[:3, 1]))   # camera space == VRM space
        elif not np.isnan(P[[0, 7, 8]]).any():
            ear_mid = (P[7] + P[8]) / 2
            q_head = q_frame(np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), P[7] - P[8], P[0] - ear_mid)
        if q_head is not None:
            rel = qmul(qinv(world["upperChest"]), q_head)
            neck = qslerp(I, rel, 0.5)
            local["neck"], local["head"] = neck, qmul(qinv(neck), rel)
        else:
            local["neck"], local["head"] = I, I

        # ---- arms + hands
        for side, s, (sh, el, wr) in ((LEFT, "left", (11, 13, 15)), (RIGHT, "right", (12, 14, 16))):
            parent = world["upperChest"]          # shoulder (clavicle) bone stays at rest
            if np.isnan(P[[sh, el, wr]]).any():
                for b in ("UpperArm", "LowerArm", "Hand"):
                    local[f"{s}{b}"] = I
                continue
            a = unit(P[el] - P[sh])
            fore = P[wr] - P[el]
            bend = fore - np.dot(fore, a) * a
            if np.linalg.norm(bend) > 0.2 * np.linalg.norm(fore):
                self.prev_bend[s] = unit(bend)
            elif self.prev_bend[s] is None:
                self.prev_bend[s] = unit(np.cross(a, [0, 1.0, 0])) if s == "left" else unit(np.cross([0, 1.0, 0], a))
            # convention: in rest space the elbow bends towards +Z (front)
            w_ua = q_frame(self.rest[f"{s}UpperArm"], np.array([0, 0, 1.0]), a, self.prev_bend[s])
            local[f"{s}UpperArm"] = qmul(qinv(parent), w_ua)

            r_la = self.rest[f"{s}LowerArm"]
            w_la = qmul(q_between(qrot(w_ua, r_la), fore), w_ua)

            # hand orientation: hand landmarks if present, else the rough pose hand points
            Hw = hands_w[side]
            if not np.isnan(Hw).any():
                Hp = Hw * MP2VRM
                h_axis, across = Hp[9] - Hp[0], Hp[5] - Hp[17]
            else:
                Hp = None
                pinky, index = (17, 19) if side == LEFT else (18, 20)
                h_axis, across = (P[pinky] + P[index]) / 2 - P[wr], P[index] - P[pinky]
            w_hand = q_frame(self.rest[f"{s}Hand"], self.rest[f"{s}HandAcross"], h_axis, across)

            # forearm takes the twist (pronation/supination), the wrist only bends
            rel = qmul(qinv(w_la), w_hand)
            tw = twist(rel, r_la)
            w_la = qmul(w_la, tw)
            local[f"{s}LowerArm"] = qmul(qinv(w_ua), w_la)
            local[f"{s}Hand"] = qmul(qinv(w_la), w_hand)

            # fingers
            for f, segs in FINGERS.items():
                w_parent = w_hand
                for seg, j0, j1 in segs:
                    name = f"{s}{f}{seg}"
                    if Hp is None:
                        local[name] = I
                        continue
                    w_b = qmul(q_between(qrot(w_parent, self.rest[name]), Hp[j1] - Hp[j0]), w_parent)
                    local[name] = qmul(qinv(w_parent), w_b)
                    w_parent = w_b
        return local


# --------------------------------------------------------------------------- expressions
def expressions(face_blend, names):
    """Map MediaPipe (ARKit-style) blendshapes to VRM 1.0 preset expressions."""
    if face_blend is None or len(face_blend) == 0 or not len(names):
        return {}
    ix = {n: i for i, n in enumerate(names)}
    g = lambda *ns: np.mean([face_blend[:, ix[n]] for n in ns if n in ix], axis=0)  # noqa: E731
    ex = {
        "aa": g("jawOpen") * 1.2,
        "oh": g("mouthFunnel"),
        "ou": g("mouthPucker"),
        "ee": g("mouthStretchLeft", "mouthStretchRight"),
        "blink": g("eyeBlinkLeft", "eyeBlinkRight") * 1.3,
        "happy": g("mouthSmileLeft", "mouthSmileRight"),
        "angry": g("browDownLeft", "browDownRight"),
        "sad": g("mouthFrownLeft", "mouthFrownRight"),
        "surprised": g("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
    }
    out = {}
    for k, v in ex.items():
        v = np.clip(np.nan_to_num(v), 0, 1)
        if v.max() > 0.08:
            out[k] = [round(float(x), 3) for x in v]
    return out


def build_clip(cleaned, meta):
    rt = Retargeter()
    n = len(cleaned["pose_world"])
    tracks = {b: [] for b in BONE_ORDER}
    prev = {}
    for i in range(n):
        fm = cleaned["face_matrix"][i] if len(cleaned["face_matrix"]) else None
        loc = rt.frame(cleaned["pose_world"][i], cleaned["hands_world"][i], fm)
        for b in BONE_ORDER:
            q = qnorm(loc.get(b, np.array([0, 0, 0, 1.0])))
            if b in prev and np.dot(prev[b], q) < 0:   # keep sign continuous for interpolation
                q = -q
            prev[b] = q
            tracks[b].extend(round(float(v), 4) for v in q)
    # drop bones that never move (saves space); player treats missing bones as rest
    tracks = {b: v for b, v in tracks.items()
              if np.abs(np.array(v).reshape(-1, 4) - [0, 0, 0, 1]).max() > 1e-3}
    return {
        "format": "psl-avatar-clip",
        "version": config.CLIP_FORMAT_VERSION,
        **meta,
        "fps": cleaned["fps"],
        "frames": n,
        "active": cleaned["active"],
        "source_range_s": cleaned.get("source_range_s"),
        "tracks": tracks,
        "expressions": expressions(cleaned["face_blend"], cleaned["blend_names"]),
        "quality": {"reps_found": cleaned["reps_found"], "hand_coverage": round(cleaned["hand_coverage"], 3)},
    }
