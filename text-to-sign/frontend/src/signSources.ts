import { ClipLoader, buildLookup, normalize, type Clip, type ClipIndex, type SignLookup } from './player'
import { FILLERS, baseOf } from './player/textToSigns'

/**
 * Sign sources for the Sign player and the Document reader.
 * psl.org.pk (FESF) clips come first; HFAD signs only fill words that psl.org.pk has no sign for,
 * so one sentence can mix both.
 *
 * HFAD = Hamza Foundation Academy for the Deaf (Lahore), CC BY 4.0: credit them wherever their signs are shown.
 * Clips: backend/hfad/build_clips_hfad.py -> data/hfad/clips, served at /clips_hfad (vite.config.ts).
 * The "HFAD trial" page is separate and unchanged (it has its own route, /hfad_clips).
 */
export const HFAD_URL = '/clips_hfad'
export const HFAD_TAG = 'hfad:'   // HFAD glosses and files get this prefix in the combined index
export const HFAD_CREDIT = 'HFAD signs: Hamza Foundation Academy for the Deaf, Lahore (CC BY 4.0)'

export const isHfadFile = (file: string) => file.startsWith(HFAD_TAG)
export const isHfadClip = (c: Pick<Clip, 'category'> | null | undefined) => /^HFAD\b/.test(c?.category ?? '')

export interface SignLibrary {
  index: ClipIndex      // psl.org.pk + tagged HFAD entries
  lookup: SignLookup
  hfadAdded: number     // words/phrases only HFAD has
}

/**
 * Combined lookup: every psl.org.pk word as before, plus HFAD words that psl.org.pk lacks.
 * An HFAD word is NOT added when psl.org.pk has it, or has its base form ("came" -> COME),
 * or when it is a filler word the planner leaves out (is, am, are, and, in, by, it...: PSL has no "to be").
 */
export function signLibrary(psl: ClipIndex, hfad: ClipIndex | null, synonyms: Record<string, string> = {}): SignLibrary {
  const base = buildLookup(psl, synonyms)
  if (!hfad) return { index: psl, lookup: base, hfadAdded: 0 }
  const tagged: ClipIndex = Object.fromEntries(Object.entries(hfad).map(([g, es]) =>
    [HFAD_TAG + g, es.map((e) => ({ ...e, file: HFAD_TAG + e.file }))]))
  const extra = buildLookup(tagged)
  // only the English / Urdu labels of HFAD signs, not their file names (romanised Urdu such as "chuky")
  const labels = new Set<string>()
  for (const es of Object.values(hfad)) for (const e of es) {
    for (const l of [...(e.english ?? '').split('/'), e.urdu ?? '']) {
      labels.add(normalize(l))
      labels.add(normalize(l.replace(/\([^)]*\)/g, ' ')))   // "play (game)" -> "play", as buildLookup does
    }
  }
  const phrases = new Map(base.phrases)
  const ranks = new Map(base.ranks)
  let maxWords = base.maxWords
  let added = 0
  for (const [k, gloss] of extra.phrases) {
    if (!labels.has(k) || phrases.has(k) || FILLERS.has(k)) continue
    if (!k.includes(' ') && baseOf(k, base) !== k) continue   // psl.org.pk signs its base form
    phrases.set(k, gloss)
    ranks.set(k, extra.ranks.get(k) ?? 4)
    maxWords = Math.max(maxWords, k.split(' ').length)
    added++
  }
  return { index: { ...psl, ...tagged }, lookup: { ...base, phrases, ranks, maxWords: Math.min(maxWords, 12) }, hfadAdded: added }
}

/** clip loader for a combined plan: "hfad:..." files come from the HFAD folder */
export function clipSource(psl: ClipLoader, hfad: ClipLoader) {
  return (file: string): Promise<Clip> => (isHfadFile(file) ? hfad.clip(file.slice(HFAD_TAG.length)) : psl.clip(file))
}

export const newHfadLoader = () => new ClipLoader(HFAD_URL)

/** HFAD index, or null when the HFAD clips are not built (then only psl.org.pk is used) */
export const loadHfadIndex = (loader: ClipLoader) => loader.index().catch(() => null)

const KEY = 'psl-use-hfad'
export function initialUseHfad(): boolean {
  try { return localStorage.getItem(KEY) !== '0' } catch { return true }
}
export function saveUseHfad(on: boolean) {
  try { localStorage.setItem(KEY, on ? '1' : '0') } catch { /* ignore */ }
}
