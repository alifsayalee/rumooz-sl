// Unit tests: pose sampling, blending and the sign sequencer (src/player/pose.ts, sequencer.ts). FR-01, FR-12.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import * as THREE from 'three'
import { blendPoses, sampleClip } from '../../src/player/pose.ts'
import { Sequencer } from '../../src/player/sequencer.ts'
import type { Clip } from '../../src/player/types.ts'

const qz = (deg: number) => { const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), (deg * Math.PI) / 180); return [q.x, q.y, q.z, q.w] }
const angleZ = (q: number[]) => (2 * Math.atan2(q[2], q[3]) * 180) / Math.PI

/** clip whose rightHand turns from `from` to `to` degrees about Z, linearly over `frames` */
function clip(frames: number, from: number, to: number, opts: Partial<Clip> = {}): Clip {
  const t: number[] = []
  for (let i = 0; i < frames; i++) t.push(...qz(from + ((to - from) * i) / Math.max(frames - 1, 1)))
  return { format: 'psl-avatar-clip', version: 1, id: 'c', gloss: 'c', fps: 30, frames, active: [10, frames - 10],
    tracks: { rightHand: t }, expressions: { aa: Array(frames).fill(0.5) }, category: 'Verbs', ...opts }
}

function fakeVrm() {
  const nodes: Record<string, THREE.Object3D> = {}
  const expr: Record<string, number> = {}
  return { nodes, expr, vrm: {
    humanoid: { getNormalizedBoneNode: (n: string) => (nodes[n] ??= new THREE.Object3D()) },
    expressionManager: { setValue: (n: string, v: number) => { expr[n] = v } },
  } as any }
}

/** run the sequencer at 60 fps until it stops; returns seconds played */
function runToEnd(seq: Sequencer, max = 60) {
  let t = 0
  while (seq.isPlaying && t < max) { seq.update(1 / 60); t += 1 / 60 }
  return t
}

test('UT-50 a clip is sampled between frames (smooth slow motion)', () => {
  const c = clip(2, 0, 90)
  assert.ok(Math.abs(angleZ(sampleClip(c, 0.5).bones.rightHand) - 45) < 1e-6)
  assert.ok(Math.abs(angleZ(sampleClip(c, -5).bones.rightHand) - 0) < 1e-6)    // clamped to first frame
  assert.ok(Math.abs(angleZ(sampleClip(c, 99).bones.rightHand) - 90) < 1e-6)   // clamped to last frame
  assert.equal(sampleClip(c, 0.5).expressions.aa, 0.5)
})

test('UT-51 two poses are blended; a bone missing from one pose counts as rest', () => {
  const a = { bones: { rightHand: qz(0) as any }, expressions: { aa: 0 } }
  const b = { bones: { rightHand: qz(80) as any, leftHand: qz(40) as any }, expressions: { aa: 1 } }
  const m = blendPoses(a, b, 0.5)
  assert.ok(Math.abs(angleZ(m.bones.rightHand) - 40) < 1e-6)
  assert.ok(Math.abs(angleZ(m.bones.leftHand) - 20) < 1e-6)
  assert.equal(m.expressions.aa, 0.5)
})

test('UT-52 signs play one after another with a cross-fade; timing matches the plan', () => {
  const { vrm } = fakeVrm()
  const seq = new Sequencer(vrm)
  const seen: number[] = []
  let ends = 0
  seq.onProgress = (i) => seen.push(i)
  seq.onEnd = () => ends++
  seq.play([clip(60, 0, 30), clip(60, 30, 60)])
  // sign 1: frames 0..53 (active end 50 + 0.1 s tail) = 1.767 s; sign 2 starts 0.2 s before that (cross-fade)
  // and plays frames 2.5..59 = 1.883 s  ->  total 1.567 + 1.883 = 3.45 s
  const t = runToEnd(seq)
  assert.ok(Math.abs(t - 3.45) < 0.03, `played ${t.toFixed(3)} s`)
  assert.deepEqual(seen, [0, 1])
  assert.equal(ends, 1)
})

test('UT-53 the avatar ends on the last frame of the last sign', () => {
  const { vrm, nodes } = fakeVrm()
  const seq = new Sequencer(vrm)
  seq.play([clip(60, 0, 30), clip(60, 30, 60)])
  runToEnd(seq)
  const q = nodes.rightHand.quaternion
  assert.ok(Math.abs(angleZ([q.x, q.y, q.z, q.w]) - 60) < 0.01)
})

test('UT-54 speed 2x halves the playing time; letters can have their own speed', () => {
  const s1 = new Sequencer(fakeVrm().vrm, { speed: 2 })
  s1.play([clip(60, 0, 30), clip(60, 30, 60)])
  assert.ok(Math.abs(runToEnd(s1) - 1.725) < 0.03)
  const s2 = new Sequencer(fakeVrm().vrm, { speed: 1, letterSpeed: 2 })
  s2.play([clip(60, 0, 30, { category: 'English Alphabet' }), clip(60, 30, 60)])
  // letter: 1.767 s at 2x; sign 2 starts at (1.767-0.2)/2 = 0.783 s and lasts 1.883 s -> 2.667 s
  assert.ok(Math.abs(runToEnd(s2) - 2.667) < 0.03)
})

test('UT-55 playing an empty list does nothing (no crash)', () => {
  const seq = new Sequencer(fakeVrm().vrm)
  seq.play([])
  assert.equal(seq.isPlaying, false)
  seq.update(0.1)
})

test('UT-81 pause holds the avatar where it is; resume carries on; progress goes 0 -> 1 (user view controls)', () => {
  const { vrm, nodes } = fakeVrm()
  const seq = new Sequencer(vrm)
  const angle = () => { const q = nodes.rightHand.quaternion; return angleZ([q.x, q.y, q.z, q.w]) }
  seq.play([clip(60, 0, 30), clip(60, 30, 60)])
  assert.equal(seq.progress, 0)
  for (let i = 0; i < 60; i++) seq.update(1 / 60)   // 1 s in
  const p = seq.progress
  assert.ok(p > 0.2 && p < 0.4, `progress ${p.toFixed(3)} after 1 s of 3.45 s`)
  seq.pause()
  assert.ok(seq.isPaused && seq.isPlaying)
  const held = angle()
  for (let i = 0; i < 120; i++) seq.update(1 / 60)  // 2 s paused: nothing moves
  assert.equal(seq.progress, p)
  assert.ok(Math.abs(angle() - held) < 1e-9)
  seq.resume()
  const t = runToEnd(seq)
  assert.ok(Math.abs(t + 1 - 3.45) < 0.03, `played ${(t + 1).toFixed(3)} s in total`)
  assert.equal(seq.progress, 1)
  seq.play([clip(60, 0, 30)]); seq.pause(); seq.play([clip(60, 0, 30)])
  assert.equal(seq.isPaused, false, 'a new play() is never paused')
})
