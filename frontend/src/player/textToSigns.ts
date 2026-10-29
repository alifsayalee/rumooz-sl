import type { ClipIndex, ClipIndexEntry } from './types'

/**
 * Text -> list of signs to play.
 *  1. Split the text into words.
 *  2. For each position, use the LONGEST phrase that exists as a sign in the dictionary
 *     (so "absent minded" becomes one sign, not two).
 *  3. Words without a sign are fingerspelled letter by letter.
 * Framework-free so the mobile app can reuse it.
 */
export type SignStep =
  | { kind: 'word'; text: string; gloss: string; entry: ClipIndexEntry }
  | { kind: 'spell'; text: string; letters: { letter: string; gloss: string; entry: ClipIndexEntry }[]; missing: string[] }

export interface SignLookup {
  phrases: Map<string, string>   // normalized phrase -> gloss
  letters: Map<string, string>   // single letter -> gloss
  maxWords: number
}

// Arabic-script diacritics (zer, zabar, pesh, shadd, ...) are optional when typing Urdu
const URDU_MARKS = /[\u064B-\u065F\u0670\u06D6-\u06ED]/g

export function normalize(s: string): string {
  return s
    .normalize('NFC')
    .toLowerCase()
    .replace(URDU_MARKS, '')
    .replace(/\u064A/g, '\u06CC')   // Arabic yeh -> Urdu yeh (keyboards differ)
    .replace(/\u0643/g, '\u06A9')   // Arabic kaf -> Urdu kaf
    .replace(/[-_]/g, ' ')
    .replace(/[^\p{L}\p{N}' ]+/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

/** Build the lookup tables once from clips_index.json. */
export function buildLookup(index: ClipIndex): SignLookup {
  const phrases = new Map<string, string>()
  const letters = new Map<string, string>()
  let maxWords = 1
  for (const [gloss, entries] of Object.entries(index)) {
    const isLetter = entries.some((e) => /alphabet/i.test(e.category ?? ''))
    if (isLetter) {
      if (/^[a-z]$/.test(gloss)) letters.set(gloss, gloss)
      continue   // letters are only used for fingerspelling, never as "words"
    }
    const keys = new Set<string>([gloss])
    for (const e of entries) {
      // "actual / actually" -> both "actual" and "actually"
      for (const part of (e.english ?? '').split('/')) keys.add(part)
      if (e.urdu) keys.add(e.urdu)
    }
    for (const k of keys) {
      const n = normalize(k)
      if (!n || phrases.has(n)) continue
      phrases.set(n, gloss)
      maxWords = Math.max(maxWords, n.split(' ').length)
    }
  }
  return { phrases, letters, maxWords: Math.min(maxWords, 5) }
}

/** Prefer the chosen variant (1 = one-handed, 2 = two-handed) when a sign has several. */
export function pickEntry(entries: ClipIndexEntry[], variant: number): ClipIndexEntry {
  return entries.find((e) => e.variant === variant) ?? entries[0]
}

export function planSigns(text: string, index: ClipIndex, lookup: SignLookup, variant = 1): SignStep[] {
  const words = normalize(text).split(' ').filter(Boolean)
  const steps: SignStep[] = []
  let i = 0
  while (i < words.length) {
    let matched = false
    for (let n = Math.min(lookup.maxWords, words.length - i); n >= 1 && !matched; n--) {
      const phrase = words.slice(i, i + n).join(' ')
      const gloss = lookup.phrases.get(phrase)
      if (gloss) {
        steps.push({ kind: 'word', text: phrase, gloss, entry: pickEntry(index[gloss], variant) })
        i += n
        matched = true
      }
    }
    if (matched) continue
    // no sign for this word -> fingerspell it
    const word = words[i++]
    const letters: { letter: string; gloss: string; entry: ClipIndexEntry }[] = []
    const missing: string[] = []
    for (const ch of word) {
      const gloss = lookup.letters.get(ch)
      if (gloss) letters.push({ letter: ch, gloss, entry: pickEntry(index[gloss], variant) })
      else if (ch !== "'") missing.push(ch)
    }
    steps.push({ kind: 'spell', text: word, letters, missing })
  }
  return steps
}

/** Flatten a plan into the clip files to play, in order. */
export function planFiles(steps: SignStep[]): string[] {
  return steps.flatMap((s) => (s.kind === 'word' ? [s.entry.file] : s.letters.map((l) => l.entry.file)))
}
