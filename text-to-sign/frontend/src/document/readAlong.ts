import { clauseStarts, normalize, planSigns, pslOrder, type ClipIndex, type SignLookup, type SignStep } from '../player'
import { isHfadFile } from '../signSources'

/**
 * Document text -> sentences the avatar signs one at a time, with a map from every sign back to
 * the words it came from, so the document view can highlight what is being signed right now.
 * Framework-free (no React), like src/player/.
 */

/** one word as shown in the document; [w0, w1) = its words after normalize() ("don't" = 2: do not) */
export interface Token { text: string; space: string; w0: number; w1: number }

export interface Sentence {
  id: number
  para: number
  text: string
  tokens: Token[]
  /** false if the token -> word mapping did not add up (then only the whole sentence is highlighted) */
  aligned: boolean
}

/** sign = psl.org.pk sign, hfad = HFAD sign (filling a psl.org.pk gap) */
export type WordKind = 'sign' | 'hfad' | 'spell' | 'drop' | 'gap'

export interface SentencePlan {
  steps: SignStep[]              // in playing order (PSL order if chosen)
  ranges: [number, number][]     // per step: its words [w0, w1)
  files: string[]                // clip files in playing order
  fileStep: number[]             // per file: which step it belongs to
  wordKind: WordKind[]           // per normalized word: how it is signed
}

/** longer sentences are cut into pieces of at most this many words (one piece = one playback) */
const MAX_WORDS = 40
const PIECE_WORDS = 30

const segmenter = typeof Intl !== 'undefined' && 'Segmenter' in Intl
  ? new Intl.Segmenter('en', { granularity: 'sentence' }) : null

function splitSentences(para: string): string[] {
  const parts = segmenter
    ? Array.from(segmenter.segment(para), (s) => s.segment)
    : para.split(/(?<=[.!?۔؟]["')\]]?)\s+/)
  return parts.map((s) => s.trim()).filter(Boolean)
}

function tokenize(text: string): { tokens: Token[]; aligned: boolean } {
  const tokens: Token[] = []
  const parts = text.split(/(\s+)/)
  let w = 0
  for (let i = 0; i < parts.length; i += 2) {
    const t = parts[i]
    if (!t) continue
    const n = normalize(t).split(' ').filter(Boolean).length
    tokens.push({ text: t, space: parts[i + 1] ?? '', w0: w, w1: w + n })
    w += n
  }
  const total = normalize(text).split(' ').filter(Boolean).length
  return { tokens, aligned: total === w }
}

/** paragraphs -> sentences (very long ones cut into pieces) */
export function toSentences(paragraphs: string[]): Sentence[] {
  const out: Sentence[] = []
  paragraphs.forEach((para, p) => {
    for (const s of splitSentences(para)) {
      const words = s.split(/\s+/)
      const pieces = words.length > MAX_WORDS
        ? Array.from({ length: Math.ceil(words.length / PIECE_WORDS) }, (_, k) => words.slice(k * PIECE_WORDS, (k + 1) * PIECE_WORDS).join(' '))
        : [s]
      for (const text of pieces) out.push({ id: out.length, para: p, text, ...tokenize(text) })
    }
  })
  return out
}

/** The sentence from token k onwards, to start signing at a clicked word. offset = normalized words skipped. */
export function sliceSentence(s: Sentence, k: number): { sub: Sentence; offset: number } {
  const text = s.tokens.slice(k).map((t) => t.text + t.space).join('').trim()
  return { sub: { ...s, text, ...tokenize(text) }, offset: s.tokens[k]?.w0 ?? 0 }
}

export interface PlanOpts { variant: number; dropFillers: boolean; pslOrder: boolean }

/** Plan one sentence. Same result as planSigns(), plus which words each sign came from. */
export function planSentence(s: Sentence, index: ClipIndex, lookup: SignLookup, o: PlanOpts): SentencePlan {
  // plan in English order first: then every step's text is the next n normalized words
  const english = planSigns(s.text, index, lookup, o.variant, { dropFillers: o.dropFillers, pslOrder: false })
  const range = new Map<SignStep, [number, number]>()
  const wordKind: WordKind[] = []
  let w = 0
  for (const st of english) {
    const n = Math.max(1, st.text.split(' ').filter(Boolean).length)
    range.set(st, [w, w + n])
    const kind: WordKind = st.kind === 'word' ? (isHfadFile(st.entry.file) ? 'hfad' : 'sign') : st.kind
    for (let k = 0; k < n; k++) wordKind.push(kind)
    w += n
  }
  const steps = o.pslOrder ? pslOrder(english, english.map((st) => range.get(st)![0]), clauseStarts(s.text)) : english
  const files: string[] = []
  const fileStep: number[] = []
  steps.forEach((st, k) => {
    if (st.kind === 'word') { files.push(st.entry.file); fileStep.push(k) }
    else if (st.kind === 'spell') for (const l of st.letters) { files.push(l.entry.file); fileStep.push(k) }
  })
  return { steps, ranges: steps.map((st) => range.get(st)!), files, fileStep, wordKind }
}

export interface Coverage { words: number; sign: number; hfad: number; spell: number; drop: number; gap: number }

export function coverage(plans: SentencePlan[]): Coverage {
  const c: Coverage = { words: 0, sign: 0, hfad: 0, spell: 0, drop: 0, gap: 0 }
  for (const p of plans) for (const k of p.wordKind) { c.words++; c[k]++ }
  return c
}

/** how a document token is signed (its first word decides) */
export function tokenKind(t: Token, plan: SentencePlan | undefined): WordKind | null {
  if (!plan || t.w1 <= t.w0) return null
  return plan.wordKind[t.w0] ?? null
}
