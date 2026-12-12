/**
 * Which way round is the text in a photo? A fast check on the pixels (a few milliseconds), so OCR reads the
 * photo once the right way up instead of trying every rotation.
 *  1. Lines of text: lines run across -> the row profile (ink per row) has strong bands (text / gap / text),
 *     the column profile is flat. Lines run down the page (photo sideways) -> the other way round.
 *  2. Which end the lines start: left-aligned text has an even left edge and a ragged right edge
 *     (short last lines of paragraphs). If the even edge is on the right, the text is upside down.
 * Works on a small greyscale copy (about 600 px). Returns null for a part it cannot tell; then the caller
 * falls back to reading and comparing Tesseract's confidence.
 */

export interface OrientationGuess {
  /** 'across' = lines are horizontal (upright or upside down); 'down' = sideways */
  lines: 'across' | 'down' | null
  /** clockwise turn that makes the text upright, or null if not sure */
  rotate: 0 | 90 | 180 | 270 | null
}

/** Otsu threshold of a greyscale image */
function otsu(gray: Uint8Array): number {
  const hist = new Array<number>(256).fill(0)
  for (const v of gray) hist[v]++
  const total = gray.length
  let sum = 0
  for (let i = 0; i < 256; i++) sum += i * hist[i]
  let sumB = 0, wB = 0, best = 0, thr = 128
  for (let t = 0; t < 256; t++) {
    wB += hist[t]
    if (!wB) continue
    const wF = total - wB
    if (!wF) break
    sumB += t * hist[t]
    const mB = sumB / wB, mF = (sum - sumB) / wF
    const between = wB * wF * (mB - mF) ** 2
    if (between > best) { best = between; thr = t }
  }
  return thr
}

/** how "banded" a profile is: variance / mean^2 */
function banding(p: number[]) {
  const mean = p.reduce((a, b) => a + b, 0) / p.length
  if (!mean) return 0
  return p.reduce((a, b) => a + (b - mean) ** 2, 0) / p.length / mean ** 2
}

function std(xs: number[]) {
  const m = xs.reduce((a, b) => a + b, 0) / xs.length
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length)
}

/**
 * For text whose lines run along `along` (length L) and are stacked along the other axis (length N):
 * how ragged the start and the end of the lines are, relative to the line length.
 * ink(i, j): pixel at position i across the stack, j along the line.
 */
function lineEdges(ink: (i: number, j: number) => boolean, N: number, L: number) {
  // ink per row of the stack -> text bands (runs of rows with ink)
  const rowInk = Array.from({ length: N }, (_, i) => { let c = 0; for (let j = 0; j < L; j++) if (ink(i, j)) c++; return c })
  const maxRow = Math.max(...rowInk)
  const bands: [number, number][] = []
  let start = -1
  for (let i = 0; i <= N; i++) {
    const on = i < N && rowInk[i] > maxRow * 0.08
    if (on && start < 0) start = i
    if (!on && start >= 0) { if (i - start >= 2) bands.push([start, i]); start = -1 }
  }
  const starts: number[] = [], ends: number[] = []
  for (const [a, b] of bands) {
    // ink along the line inside this band; ignore specks (need ink in 2+ rows of the band at that position)
    const colInk = Array.from({ length: L }, (_, j) => { let c = 0; for (let i = a; i < b; i++) if (ink(i, j)) c++; return c })
    const first = colInk.findIndex((c) => c >= 2)
    let last = -1
    for (let j = L - 1; j >= 0; j--) if (colInk[j] >= 2) { last = j; break }
    if (first < 0 || last - first < L * 0.15) continue   // too short to be a line of text
    starts.push(first)
    ends.push(last)
  }
  if (starts.length < 3) return null
  return { start: std(starts) / L, end: std(ends) / L, lines: starts.length }
}

export function guessOrientation(gray: Uint8Array, w: number, h: number): OrientationGuess {
  const thr = Math.min(otsu(gray), 200)
  const isInk = (x: number, y: number) => gray[y * w + x] < thr
  const rows = Array.from({ length: h }, (_, y) => { let c = 0; for (let x = 0; x < w; x++) if (isInk(x, y)) c++; return c })
  const cols = Array.from({ length: w }, (_, x) => { let c = 0; for (let y = 0; y < h; y++) if (isInk(x, y)) c++; return c })
  const r = banding(rows), c = banding(cols)
  const lines = r > 1.4 * c ? 'across' : c > 1.4 * r ? 'down' : null
  if (!lines) return { lines: null, rotate: null }

  // ragged edges, read in the direction of the lines
  const e = lines === 'across'
    ? lineEdges((i, j) => isInk(j, i), h, w)            // stack = rows (y), along = x
    : lineEdges((i, j) => isInk(i, j), w, h)            // stack = columns (x), along = y
  if (!e) return { lines, rotate: null }
  const clear = Math.max(e.start, e.end) > 1.5 * Math.min(e.start, e.end)
  if (!clear) return { lines, rotate: null }
  const evenAtStart = e.start < e.end                    // even edge at left (across) / top (down)
  if (lines === 'across') return { lines, rotate: evenAtStart ? 0 : 180 }
  // sideways: even edge at the top -> the line starts are at the top -> turned 90° clockwise -> turn 270° back
  return { lines, rotate: evenAtStart ? 270 : 90 }
}
