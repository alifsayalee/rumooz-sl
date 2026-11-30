import * as THREE from 'three'
import type { VRM, VRMHumanBoneName } from '@pixiv/three-vrm'
import type { Clip, Pose } from './types'

type Q = [number, number, number, number]
const IDENTITY: Q = [0, 0, 0, 1]
const qa = new THREE.Quaternion()
const qb = new THREE.Quaternion()

/** Read one (fractional) frame of a clip, interpolating between neighbouring frames. */
export function sampleClip(clip: Clip, frame: number): Pose {
  const f = Math.min(Math.max(frame, 0), clip.frames - 1)
  const i0 = Math.floor(f)
  const i1 = Math.min(i0 + 1, clip.frames - 1)
  const t = f - i0
  const bones: Pose['bones'] = {}
  for (const [bone, arr] of Object.entries(clip.tracks)) {
    qa.fromArray(arr, i0 * 4)
    qb.fromArray(arr, i1 * 4)
    qa.slerp(qb, t)
    bones[bone] = [qa.x, qa.y, qa.z, qa.w]
  }
  const expressions: Pose['expressions'] = {}
  for (const [name, arr] of Object.entries(clip.expressions ?? {})) {
    expressions[name] = arr[i0] * (1 - t) + arr[i1] * t
  }
  return { bones, expressions }
}

/** Blend two poses (w = 0 -> a, w = 1 -> b). Bones missing from a pose count as rest (identity). */
export function blendPoses(a: Pose, b: Pose, w: number): Pose {
  const bones: Pose['bones'] = {}
  for (const name of new Set([...Object.keys(a.bones), ...Object.keys(b.bones)])) {
    qa.fromArray(a.bones[name] ?? IDENTITY)
    qb.fromArray(b.bones[name] ?? IDENTITY)
    qa.slerp(qb, w)
    bones[name] = [qa.x, qa.y, qa.z, qa.w]
  }
  const expressions: Pose['expressions'] = {}
  for (const name of new Set([...Object.keys(a.expressions), ...Object.keys(b.expressions)])) {
    expressions[name] = (a.expressions[name] ?? 0) * (1 - w) + (b.expressions[name] ?? 0) * w
  }
  return { bones, expressions }
}

/** Put a pose on the avatar. Bones not in the pose are reset to rest. */
export function applyPose(vrm: VRM, pose: Pose, drivenBones: Iterable<string>) {
  for (const name of drivenBones) {
    const node = vrm.humanoid.getNormalizedBoneNode(name as VRMHumanBoneName)
    if (!node) continue
    node.quaternion.fromArray(pose.bones[name] ?? IDENTITY)
  }
  const em = vrm.expressionManager
  if (em) {
    for (const name of ['aa', 'ih', 'ou', 'ee', 'oh', 'blink', 'happy', 'angry', 'sad', 'surprised', 'relaxed']) {
      em.setValue(name, Math.min(1, Math.max(0, pose.expressions[name] ?? 0)))
    }
  }
}

/** Relaxed standing pose (arms down) used before the first sign and after the last one. */
export function idlePose(): Pose {
  const e = (x: number, y: number, z: number): Q => {
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(x, y, z))
    return [q.x, q.y, q.z, q.w]
  }
  const bones: Pose['bones'] = {
    leftUpperArm: e(0, 0, -1.2), rightUpperArm: e(0, 0, 1.2),
    leftLowerArm: e(0, -0.25, 0), rightLowerArm: e(0, 0.25, 0),
  }
  for (const s of ['left', 'right']) {
    const sign = s === 'left' ? -1 : 1
    for (const f of ['Index', 'Middle', 'Ring', 'Little']) {
      bones[`${s}${f}Proximal`] = e(0, 0, sign * 0.25)
      bones[`${s}${f}Intermediate`] = e(0, 0, sign * 0.3)
      bones[`${s}${f}Distal`] = e(0, 0, sign * 0.2)
    }
  }
  return { bones, expressions: {} }
}
