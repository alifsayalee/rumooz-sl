/**
 * Drawing the learner's own points over their replay. Point numbers follow the layout the server sends
 * (xy75): pose 0-32 (MediaPipe BlazePose), left hand 33-53, right hand 54-74 (MediaPipe hand, 21 points each).
 * Only shoulders, arms and hands are drawn: they carry the sign.
 */
import type { Overlay } from '../types'

const ARMS: [number, number][] = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16]]   // shoulders and arms
const HAND: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
]
export const BONES: [number, number][] = [
  ...ARMS,
  ...HAND.map(([a, b]): [number, number] => [33 + a, 33 + b]),
  ...HAND.map(([a, b]): [number, number] => [54 + a, 54 + b]),
]

/** Index of the frame shown at time t (ms): the last frame whose time is not after t. */
export function frameAt(t_ms: number[], t: number): number {
  let lo = 0, hi = t_ms.length - 1
  if (hi < 0) return -1
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1
    if (t_ms[mid] <= t) lo = mid
    else hi = mid - 1
  }
  return lo
}

export function draw(ctx: CanvasRenderingContext2D, overlay: Overlay, t: number): void {
  const { width: w, height: h } = ctx.canvas
  ctx.clearRect(0, 0, w, h)
  const i = frameAt(overlay.t_ms, t)
  const f = overlay.frames[i]
  if (!f) return
  ctx.lineWidth = Math.max(2, w / 200)
  for (const [a, b] of BONES) {
    const p = f[a], q = f[b]
    if (!p || !q) continue
    ctx.strokeStyle = a >= 33 ? '#ffd166' : '#06d6a0'
    ctx.beginPath()
    ctx.moveTo(p[0] * w, p[1] * h)
    ctx.lineTo(q[0] * w, q[1] * h)
    ctx.stroke()
  }
}
