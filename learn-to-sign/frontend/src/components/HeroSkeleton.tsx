import { useEffect, useRef, useState } from 'react'
import hero from '../assets/hero_points.json'
import { BONES, frameAt } from '../lib/skeleton'

type Sign = { gloss: string; word: string; urdu: string; t_ms: number[]; frames: ([number, number] | null)[][] }
type Pt = [number, number] | null
type Box = { x0: number; y0: number; x1: number; y1: number }

/** Drop the still frames before the hands come up and after they go down, and find the room each sign needs. */
function prepare(s: Sign): Sign & { box: Box } {
  const hasHand = (f: Pt[]) => f.slice(33).some(Boolean)
  let a = s.frames.findIndex(hasHand), b = s.frames.length - 1
  while (b > 0 && !hasHand(s.frames[b])) b--
  if (a < 0) { a = 0; b = s.frames.length - 1 }
  a = Math.max(0, a - 3); b = Math.min(s.frames.length - 1, b + 3)
  // the hand finder misses a hand now and then: keep its last points for a few frames so it doesn't flicker
  const frames = s.frames.slice(a, b + 1).map(f => f.slice())
  // a kept hand moves with its body wrist (left hand 33-53 with wrist 15, right hand 54-74 with wrist 16)
  for (const [h0, h1, w] of [[33, 54, 15], [54, 75, 16]]) {
    let gap = 0
    for (let i = 1; i < frames.length; i++) {
      if (frames[i][h0]) { gap = 0; continue }
      const prev = frames[i - 1], cur = frames[i], pw = prev[w], cw = cur[w]
      if (++gap > 8 || !prev[h0] || !pw || !cw) continue
      const dx = cw[0] - pw[0], dy = cw[1] - pw[1]
      for (let j = h0; j < h1; j++) { const q = prev[j]; cur[j] = q ? [q[0] + dx, q[1] + dy] : null }
    }
  }
  const t0 = s.t_ms[a]
  const t_ms = s.t_ms.slice(a, b + 1).map(t => t - t0)
  const box = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity }
  for (const f of frames) {
    for (const p of f) {
      if (!p) continue
      box.x0 = Math.min(box.x0, p[0]); box.x1 = Math.max(box.x1, p[0])
      box.y0 = Math.min(box.y0, p[1]); box.y1 = Math.max(box.y1, p[1])
    }
    const ls = f[11], rs = f[12]
    if (ls && rs) box.y0 = Math.min(box.y0, (ls[1] + rs[1]) / 2 - Math.hypot(ls[0] - rs[0], ls[1] - rs[1]) * 0.92)
  }
  return { ...s, frames, t_ms, box }
}
const SIGNS = (hero as { signs: Sign[] }).signs.map(prepare)
const HOLD_MS = 700           // pause on the last frame before the next sign

/**
 * Home page picture: the body and hand points of verified signs, as MediaPipe found them in the HFAD
 * teacher videos (frontend/scripts/make_hero_points.py), drawn as a moving skeleton. No drawn hands.
 */
export function HeroSkeleton() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [n, setN] = useState(0)

  useEffect(() => {
    const c = canvasRef.current
    if (!c || !SIGNS.length) return
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const css = getComputedStyle(document.documentElement)
    const arm = css.getPropertyValue('--accent').trim() || '#1f6f5c'
    const hand = css.getPropertyValue('--unsure').trim() || '#9a5b00'
    let raf = 0, which = 0, start = performance.now()
    const paint = (now: number) => {
      const s = SIGNS[which]
      const end = s.t_ms[s.t_ms.length - 1] ?? 0
      let t = now - start
      if (!still && t > end + HOLD_MS) { which = (which + 1) % SIGNS.length; setN(which); start = now; t = 0 }
      const f = SIGNS[which].frames[frameAt(SIGNS[which].t_ms, still ? end * 0.55 : t)]
      const r = c.getBoundingClientRect(), dpr = window.devicePixelRatio || 1
      if (c.width !== Math.round(r.width * dpr)) { c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr) }
      const ctx = c.getContext('2d')
      if (ctx && f) draw(ctx, f, SIGNS[which].box, arm, hand)
      if (!still) raf = requestAnimationFrame(paint)
    }
    raf = requestAnimationFrame(paint)
    return () => cancelAnimationFrame(raf)
  }, [])

  const s = SIGNS[n]
  return (
    <div className="hero-stage">
      <canvas ref={canvasRef} role="img" aria-label={s ? `Moving points of the sign "${s.word}"` : 'Moving sign points'} />
      <span className="hero-tag">Points from a real signer</span>
      {s && (
        <div className="hero-caption">
          <b>{s.word}</b>
          <span className="urdu" lang="ur" dir="rtl">{s.urdu}</span>
        </div>
      )}
    </div>
  )
}

function draw(ctx: CanvasRenderingContext2D, f: Pt[], box: Box, arm: string, hand: string) {
  const { width: w, height: h } = ctx.canvas
  // fit the whole sign (head included) inside the stage, leaving room for the caption at the bottom
  const top = h * 0.1, bottom = h * 0.22, side = w * 0.08
  const size = Math.min((w - 2 * side) / (box.x1 - box.x0), (h - top - bottom) / (box.y1 - box.y0))
  const ox = (w - (box.x1 - box.x0) * size) / 2 - box.x0 * size, oy = top - box.y0 * size
  const X = (p: [number, number]) => ox + p[0] * size, Y = (p: [number, number]) => oy + p[1] * size
  ctx.clearRect(0, 0, w, h)
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  // head: a circle above the middle of the shoulders, sized from them (the points have no face)
  const ls = f[11], rs = f[12]
  if (ls && rs) {
    const mx = (ls[0] + rs[0]) / 2, my = (ls[1] + rs[1]) / 2, sw = Math.hypot(ls[0] - rs[0], ls[1] - rs[1])
    ctx.strokeStyle = arm
    ctx.lineWidth = size / 90
    ctx.globalAlpha = 0.35
    ctx.beginPath()
    ctx.moveTo(X([mx, my]), Y([mx, my]))
    ctx.lineTo(X([mx, my - sw * 0.35]), Y([mx, my - sw * 0.35]))
    ctx.stroke()
    ctx.beginPath()
    ctx.arc(X([mx, my - sw * 0.62]), Y([mx, my - sw * 0.62]), sw * 0.27 * size, 0, Math.PI * 2)
    ctx.stroke()
    ctx.globalAlpha = 1
  }
  for (const [a, b] of BONES) {
    const p = f[a], q = f[b]
    if (!p || !q) continue
    const isHand = a >= 33
    ctx.strokeStyle = isHand ? hand : arm
    ctx.lineWidth = isHand ? size / 170 : size / 75
    ctx.beginPath()
    ctx.moveTo(X(p), Y(p))
    ctx.lineTo(X(q), Y(q))
    ctx.stroke()
  }
  ctx.fillStyle = hand
  for (let i = 33; i < 75; i++) {
    const p = f[i]
    if (!p) continue
    ctx.beginPath()
    ctx.arc(X(p), Y(p), size / 140, 0, Math.PI * 2)
    ctx.fill()
  }
}
