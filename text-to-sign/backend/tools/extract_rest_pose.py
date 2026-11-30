"""
Read a .vrm avatar and save its skeleton rest pose (T-pose) to shared/rest_pose.json.

The retargeting step only needs the *directions* of the bones in rest pose
(e.g. "the left index finger points along +X, slightly forward"), not the avatar
mesh. Any VRoid / VRM 1.0 avatar has nearly the same rest pose, so this file is
generated once and the backend never needs the avatar itself.

Usage:
    python backend/tools/extract_rest_pose.py frontend/public/avatar/jensen1.vrm
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def read_glb_json(path):
    b = Path(path).read_bytes()
    magic, _, _ = struct.unpack("<4sII", b[:12])
    if magic != b"glTF":
        raise ValueError("not a .vrm/.glb file")
    length, _ = struct.unpack("<I4s", b[12:20])
    return json.loads(b[20:20 + length])


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], dtype=float).reshape(4, 4).T
    m = np.eye(4)
    s = np.diag(n.get("scale", [1, 1, 1]))
    m[:3, :3] = quat_to_mat(n.get("rotation", [0, 0, 0, 1])) @ s
    m[:3, 3] = n.get("translation", [0, 0, 0])
    return m


def main(vrm_path, out_path=config.REST_POSE_FILE):
    g = read_glb_json(vrm_path)
    ext = g.get("extensions", {})
    if "VRMC_vrm" in ext:
        bones = {k: v["node"] for k, v in ext["VRMC_vrm"]["humanoid"]["humanBones"].items()}
        flip = 1.0          # VRM 1.0 faces +Z
    elif "VRM" in ext:
        bones = {b["bone"]: b["node"] for b in ext["VRM"]["humanoid"]["humanBones"]}
        flip = -1.0         # VRM 0.x faces -Z; three-vrm rotates it 180 deg -> mirror X and Z
    else:
        raise ValueError("no VRM humanoid extension found")

    # world matrices of all nodes
    parent = {}
    for i, n in enumerate(g["nodes"]):
        for c in n.get("children", []):
            parent[c] = i
    cache = {}

    def world(i):
        if i not in cache:
            m = node_matrix(g["nodes"][i])
            cache[i] = world(parent[i]) @ m if i in parent else m
        return cache[i]

    pos = {}
    for name, idx in bones.items():
        p = world(idx)[:3, 3].copy()
        p[0] *= flip
        p[2] *= flip
        pos[name] = [round(float(v), 5) for v in p]

    out = {
        "source": Path(vrm_path).name,
        "note": "World positions (metres) of humanoid bones in rest pose (T-pose), "
                "VRM 1.0 axes: +X = character's left, +Y = up, +Z = character's front.",
        "positions": pos,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1))
    print(f"saved {len(pos)} bones -> {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])
