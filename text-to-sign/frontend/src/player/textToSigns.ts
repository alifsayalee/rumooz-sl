import type { ClipIndex, ClipIndexEntry } from './types'

/**
 * Text -> list of signs to play.
 *  1. Normalize: lowercase, expand contractions ("don't" -> "do not"), drop possessive 's.
 *  2. For each position, use the LONGEST phrase that exists as a sign in the dictionary
 *     (so "absent minded" becomes one sign, not two). Phrases are tried as typed, then with
 *     words reduced to their base form ("going" -> go, "books" -> book, "went" -> go).
 *     Synonyms from signSynonyms.json ("fridge" -> refrigerator) count too, below real labels.
 *  3. Filler words with no sign ("the", "is", "to", helper "do" in "do you...") are left out.
 *     Pronouns with no sign yet (I, me, he, she...) are marked as gaps instead of being spelled.
 *  4. Words still without a sign are fingerspelled letter by letter.
 *  5. PSL word order, per clause: time first, verb last, then want/need/like/can, then NOT, then the
 *     question word ("I went to the hospital yesterday" -> YESTERDAY HOSPITAL GO).
 * Framework-free so the mobile app (and a server route) can reuse it.
 */
export type SignStep =
  | { kind: 'word'; text: string; gloss: string; entry: ClipIndexEntry; via?: 'base form' | 'synonym' }
  | { kind: 'spell'; text: string; letters: { letter: string; gloss: string; entry: ClipIndexEntry }[]; missing: string[] }
  | { kind: 'drop'; text: string }   // filler word with no sign, left out on purpose
  | { kind: 'gap'; text: string }    // pronoun with no sign in the dictionary yet (I, me, he, she...): skipped

export interface SignLookup {
  phrases: Map<string, string>   // normalized phrase -> gloss
  letters: Map<string, string>   // single letter -> gloss
  ranks: Map<string, number>     // normalized phrase -> category rank of its gloss (lower = more everyday)
  synonyms: Set<string>          // phrases that are synonyms, not real dictionary labels
  maxWords: number
}

export interface PlanOptions {
  /** leave out filler words that have no sign (default true) */
  dropFillers?: boolean
  /** reorder each clause into PSL order: time first, verb last (default true) */
  pslOrder?: boolean
}

// ---------------------------------------------------------------- normalize

// Arabic-script diacritics (zer, zabar, pesh, shadd, ...) are optional when typing Urdu
const URDU_MARKS = /[ً-ٰٟۖ-ۭ]/g

// applied to dictionary labels AND to input, so both sides always agree
const CONTRACTIONS: [RegExp, string][] = [
  [/\bcan't\b/g, 'can not'], [/\bcannot\b/g, 'can not'], [/\bwon't\b/g, 'will not'], [/\bshan't\b/g, 'shall not'],
  [/\b([a-z]+)n't\b/g, '$1 not'],                       // don't, isn't, didn't, doesn't ...
  [/\blet's\b/g, 'let us'],
  [/\b(it|that|what|where|when|who|how|there|here|he|she)'s\b/g, '$1 is'],
  [/'m\b/g, ' am'], [/'re\b/g, ' are'], [/'ve\b/g, ' have'], [/'ll\b/g, ' will'], [/'d\b/g, ' would'],
  [/'s\b/g, ''],                                        // possessive: "ali's" -> "ali"
]

export function normalize(s: string): string {
  let t = s
    .normalize('NFC')
    .toLowerCase()
    .replace(/[‘’ʼ]/g, "'")   // curly apostrophes -> '
  for (const [re, to] of CONTRACTIONS) t = t.replace(re, to)
  return t
    .replace(URDU_MARKS, '')
    .replace(/ي/g, 'ی')   // Arabic yeh -> Urdu yeh (keyboards differ)
    .replace(/ك/g, 'ک')   // Arabic kaf -> Urdu kaf
    .replace(/[-_]/g, ' ')
    .replace(/[^\p{L}\p{N}' ]+/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

// ---------------------------------------------------------------- dictionary lookup

// When two signs share a label, the more everyday category wins (lower rank).
// Categories not listed are specialist ones (Textile, Carpentry, Computer, Brand Names, ...): rank 4.
const CATEGORY_RANK: Record<string, number> = {
  'Sentences': 0,
  'Verbs': 1, 'Nouns - General': 1, 'Adjectives': 1, 'Adverbs': 1, 'Pronouns': 1, 'Prepositions': 1,
  'Calendar and Time': 1, 'Numbers': 1, 'Colors': 1,
  'Family and Marriage': 2, 'Food - General': 2, 'Food Dishes': 2, 'Drinks': 2, 'Fruits': 2, 'Vegetables': 2,
  'Classroom': 2, 'Education': 2, 'Health and Medical Care': 2, 'Weather': 2, 'Around The House': 2,
  'Kitchen': 2, 'Bathroom': 2, 'Bedroom': 2, 'Living Room': 2, 'Clothes and Accessories': 2, 'Body Anatomy': 2,
  'Buildings and Places': 2, 'Transport': 2, 'Professions': 2, 'Mammals': 2, 'Birds': 2, 'Islamic Signs': 2,
  'Holidays and Celebrations': 2, 'Hygiene': 2, 'Pakistan Places': 2, 'Countries and Continents': 2,
  'Sports and Games': 2, 'Office': 2, 'Life Skills Training': 2, 'Hospitality': 2,
  'Grammar': 3, 'Appliances': 3, 'Media': 3, 'Banking': 3,
}
export const SPECIALIST_RANK = 4
export const categoryRank = (c?: string | null) => CATEGORY_RANK[c ?? ''] ?? SPECIALIST_RANK

/**
 * Build the lookup tables once from clips_index.json.
 * `synonyms` (word -> gloss, from signSynonyms.json) are added last: a real label always wins.
 */
export function buildLookup(index: ClipIndex, synonyms: Record<string, string> = {}): SignLookup {
  // label -> best gloss so far. Exact labels beat bracket-free versions ("friend (female)" -> "friend"),
  // then the more everyday category wins, then the first one seen.
  const best = new Map<string, { gloss: string; rank: number; head: boolean }>()
  const letters = new Map<string, string>()
  const offer = (label: string, gloss: string, rank: number, head: boolean) => {
    const n = normalize(label)
    if (!n) return
    const cur = best.get(n)
    if (!cur || (cur.head && !head) || (cur.head === head && rank < cur.rank)) best.set(n, { gloss, rank, head })
  }
  for (const [gloss, entries] of Object.entries(index)) {
    const isLetter = entries.some((e) => /alphabet/i.test(e.category ?? ''))
    if (isLetter) {
      if (/^[a-z]$/.test(gloss)) letters.set(gloss, gloss)
      continue   // letters are only used for fingerspelling, never as "words"
    }
    const rank = Math.min(...entries.map((e) => categoryRank(e.category)))
    const labels = new Set<string>([gloss])
    for (const e of entries) {
      // "actual / actually" -> both "actual" and "actually"
      for (const part of (e.english ?? '').split('/')) labels.add(part)
      if (e.urdu) labels.add(e.urdu)
    }
    for (const l of labels) {
      offer(l, gloss, rank, false)
      const head = l.replace(/\([^)]*\)/g, ' ')   // "play (game)" -> "play"
      if (head !== l) offer(head, gloss, rank, true)
    }
  }
  const phrases = new Map<string, string>()
  const ranks = new Map<string, number>()
  const syn = new Set<string>()
  let maxWords = 1
  for (const [k, v] of best) {
    phrases.set(k, v.gloss)
    ranks.set(k, v.rank)
    maxWords = Math.max(maxWords, k.split(' ').length)
  }
  for (const [word, gloss] of Object.entries(synonyms)) {
    const n = normalize(word)
    if (!n || phrases.has(n) || !index[gloss]) continue
    phrases.set(n, gloss)
    ranks.set(n, Math.min(...index[gloss].map((e) => categoryRank(e.category))))
    syn.add(n)
    maxWords = Math.max(maxWords, n.split(' ').length)
  }
  return { phrases, letters, ranks, synonyms: syn, maxWords: Math.min(maxWords, 12) }
}

/** Prefer the chosen variant (1 = one-handed, 2 = two-handed) when a sign has several. */
export function pickEntry(entries: ClipIndexEntry[], variant: number): ClipIndexEntry {
  return entries.find((e) => e.variant === variant) ?? entries[0]
}

// ---------------------------------------------------------------- base forms

const IRREGULAR: Record<string, string> = {
  went: 'go', gone: 'go', goes: 'go', ate: 'eat', eaten: 'eat', came: 'come', saw: 'see', seen: 'see',
  did: 'do', done: 'do', does: 'do', had: 'have', has: 'have', said: 'say', made: 'make', took: 'take',
  taken: 'take', gave: 'give', given: 'give', got: 'get', gotten: 'get', knew: 'know', known: 'know',
  thought: 'think', felt: 'feel', left: 'leave', lost: 'lose', bought: 'buy', brought: 'bring',
  taught: 'teach', caught: 'catch', sold: 'sell', told: 'tell', found: 'find', sent: 'send', spent: 'spend',
  built: 'build', paid: 'pay', met: 'meet', ran: 'run', sat: 'sit', stood: 'stand', understood: 'understand',
  wrote: 'write', written: 'write', spoke: 'speak', spoken: 'speak', drank: 'drink', drunk: 'drink',
  slept: 'sleep', woke: 'wake', began: 'begin', begun: 'begin', broke: 'break', broken: 'break',
  chose: 'choose', chosen: 'choose', drove: 'drive', driven: 'drive', fell: 'fall', fallen: 'fall',
  flew: 'fly', forgot: 'forget', forgotten: 'forget', heard: 'hear', held: 'hold', kept: 'keep',
  meant: 'mean', rode: 'ride', rang: 'ring', sang: 'sing', swam: 'swim', threw: 'throw',
  thrown: 'throw', wore: 'wear', won: 'win', children: 'child', men: 'man', women: 'woman', feet: 'foot',
  teeth: 'tooth', mice: 'mouse', people: 'person', better: 'good', best: 'good', worse: 'bad', worst: 'bad',
  being: 'be', clothing: 'clothes',
}

// Pronoun forms the dictionary has under another form. ASSUMPTION (check with a PSL signer): subject and
// object pronouns share one pointing sign, and possessives use the "mine/yours" sign.
// Used even though the word has a sign of its own, because that sign means something else in a sentence.
// ASSUMPTION (check with a PSL signer): modal "can" is signed with ABLE; the dictionary's "can" is a tin can.
const OVERRIDES: Record<string, string> = { can: 'able', could: 'able' }

const ALIASES: Record<string, string> = {
  me: 'i', my: 'mine', your: 'yours', their: 'theirs', they: 'them', ours: 'our',
  phone: 'mobile phone', mobile: 'mobile phone', cellphone: 'mobile phone',
}

/**
 * possible base forms by suffix: studies -> study, going -> go, liked -> like, slowly -> slow.
 * The "+e" form is tried before the bare stem (using -> use, not US; hated -> hate, not HAT; notes -> note,
 * not NOT), and a one-letter stem is never extended (wing -> spelled, not WE). Defect D-08, Dec 2026.
 */
function stems(w: string): string[] {
  const out: string[] = []
  const add = (s: string) => { if (s.length >= 2 && !out.includes(s)) out.push(s) }
  const undouble = (b: string) => { if (/([b-df-hj-np-tv-z])\1$/.test(b)) add(b.slice(0, -1)) }
  if (/(ies|ied)$/.test(w)) add(w.slice(0, -3) + 'y')
  if (w.endsWith('ing')) { const b = w.slice(0, -3); if (b.length >= 2) { add(b + 'e'); add(b) } undouble(b) }
  if (w.endsWith('ed')) { const b = w.slice(0, -2); add(w.slice(0, -1)); add(b); undouble(b) }
  if (w.endsWith('es')) { add(w.slice(0, -1)); add(w.slice(0, -2)) }
  if (w.endsWith('s') && !w.endsWith('ss')) add(w.slice(0, -1))
  if (w.endsWith('ily')) add(w.slice(0, -3) + 'y')
  if (w.endsWith('ly')) add(w.slice(0, -2))
  return out
}

/** the word itself if it has a sign, else the first base form / alias that has one, else the word */
export function baseOf(w: string, lookup: SignLookup): string {
  const has = (k: string) => lookup.phrases.has(k)
  const o = OVERRIDES[w]
  if (o && has(o)) return o
  const irr = IRREGULAR[w]
  // "saw" is a Carpentry tool, but in a sentence it is almost always "see"
  if (has(w) && !(irr && has(irr) && (lookup.ranks.get(w) ?? 0) >= SPECIALIST_RANK)) return w
  if (irr && has(irr)) return irr
  for (const s of stems(w)) if (has(s)) return s
  const a = ALIASES[w]
  if (a && has(a)) return a
  return w
}

// ---------------------------------------------------------------- planning

// left out when they have no sign of their own (PSL has no articles or "to be"; "very" is shown on the face)
export const FILLERS = new Set([
  'a', 'an', 'the', 'is', 'am', 'are', 'was', 'were', 'been', 'being',
  'to', 'of', 'at', 'in', 'on', 'by', 'with', 'and', 'or', 'it', 'its', 'let',
  'will', 'would', 'shall', 'very', 'really', 'just',
])
// "do/does/did" is a helper verb, not the verb "do", when it is followed by a pronoun or "not"
// ("do you...", "did not..."), comes after a question word ("how much does..."), or starts a
// question about a thing ("does this...")
const AUX_NEXT = new Set(['i', 'you', 'we', 'they', 'he', 'she', 'it', 'u', 'not'])
const WH = new Set(['what', 'where', 'when', 'why', 'how', 'who', 'which', 'much', 'many'])
const DETERMINERS = new Set(['this', 'that', 'these', 'those', 'the', 'a', 'your', 'my', 'his', 'her', 'our', 'their'])
// pronouns the dictionary has no sign for (PSL points instead). Shown as gaps, not fingerspelled:
// spelling "I" would show the letter I, which means something else.
export const PRONOUN_GAPS = new Set(['i', 'me', 'he', 'she', 'him', 'her', 'myself', 'himself', 'herself'])

export function planSigns(text: string, index: ClipIndex, lookup: SignLookup, variant = 1, opts: PlanOptions = {}): SignStep[] {
  const dropFillers = opts.dropFillers ?? true
  const words = normalize(text).split(' ').filter(Boolean)
  const bases = words.map((w) => baseOf(w, lookup))
  const steps: SignStep[] = []
  const at: number[] = []   // word position of each step (for clause boundaries)
  let i = 0
  const push = (st: SignStep) => { steps.push(st); at.push(i) }
  const sign = (shown: string, gloss: string, via?: 'base form' | 'synonym') =>
    push({ kind: 'word', text: shown, gloss, entry: pickEntry(index[gloss], variant), via })
  const need = lookup.phrases.get('need')
  while (i < words.length) {
    const w = words[i]
    const next = words[i + 1]
    const prev = words[i - 1]
    // helper words: they may have a sign of their own ("do", "let", "get"), so decide before matching
    const helperDo = dropFillers && ['do', 'does', 'did'].includes(w) && !!next &&
      (AUX_NEXT.has(next) || WH.has(prev ?? '') || (i === 0 && w !== 'do' && DETERMINERS.has(next)))
    const haveTo = dropFillers && !!need && next === 'to' && ['have', 'has', 'had', 'got'].includes(w)   // "have to go" = need to go
    const letUs = dropFillers && w === 'let' && next === 'us'                                          // "let's go" = we go
    const minN = helperDo || haveTo || letUs ? 2 : 1   // a longer phrase starting here still wins

    // longest phrase first: as said, then with base forms
    let matched = false
    for (let n = Math.min(lookup.maxWords, words.length - i); n >= minN && !matched; n--) {
      // single words: base form first (it is the word itself unless an override or base form applies)
      for (const seq of n === 1 ? [bases] : [words, bases]) {
        const key = seq.slice(i, i + n).join(' ')
        const gloss = lookup.phrases.get(key)
        if (gloss) {
          const said = words.slice(i, i + n).join(' ')
          sign(said, gloss, lookup.synonyms.has(key) ? 'synonym' : key !== said ? 'base form' : undefined)
          i += n
          matched = true
          break
        }
      }
    }
    if (matched) continue

    if (haveTo) { sign(`${w} to`, need!); i += 2; continue }
    if (helperDo) { push({ kind: 'drop', text: w }); i++; continue }
    if (letUs) {
      push({ kind: 'drop', text: w })
      const we = lookup.phrases.get('we')
      if (we) { sign('us', we); i += 2 } else i++
      continue
    }
    if (dropFillers && FILLERS.has(w)) { push({ kind: 'drop', text: w }); i++; continue }
    if (PRONOUN_GAPS.has(w)) { push({ kind: 'gap', text: w }); i++; continue }

    // no sign for this word -> fingerspell it
    const letters: { letter: string; gloss: string; entry: ClipIndexEntry }[] = []
    const missing: string[] = []
    for (const ch of w) {
      const gloss = lookup.letters.get(ch)
      if (gloss) letters.push({ letter: ch, gloss, entry: pickEntry(index[gloss], variant) })
      else if (ch !== "'") missing.push(ch)
    }
    push({ kind: 'spell', text: w, letters, missing })
    i++
  }
  return opts.pslOrder ?? true ? pslOrder(steps, at, clauseStarts(text)) : steps
}

// ---------------------------------------------------------------- PSL word order

// Rules (Indo-Pakistani SL is verb-final; time first; NOT and question words at the end of the clause).
// Sources: Zeshan's IPSL grammar via Pfau & Quer; Indian SL course material (NIOS ch. 10) - confirm with a PSL signer.
const TIME_FRONT = new Set([
  'yesterday', 'today', 'tomorrow', 'tonight', 'now', 'later', 'soon', 'morning', 'evening', 'night', 'afternoon',
  'noon', 'midnight', 'always', 'sometimes', 'often', 'usually', 'nowadays', 'lately',
  'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday',
  'january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december',
])
const TIME_MODIFIERS = new Set(['last', 'next', 'this', 'every', 'each'])   // "last night" moves as one unit
const MODALS = new Set(['want', 'need', 'like', 'love', 'able', 'should', 'must'])   // after the main verb: "WATER DRINK WANT"
const NEGATIONS = new Set(['not', 'no', 'never'])
const QUESTIONS = new Set(['what', 'where', 'when', 'why', 'how', 'who', 'which', 'how much', 'how many'])
const CLAUSE_SIGNS = new Set(['but', 'because'])   // clause boundaries that stay where they are

/** word positions where a new clause starts (after . ! ? ; , :) */
export function clauseStarts(text: string): Set<number> {
  const starts = new Set<number>([0])
  let n = 0
  for (const chunk of text.split(/[.!?;,:\u061F\u06D4]+/)) {   // also Urdu ? and full stop
    n += normalize(chunk).split(' ').filter(Boolean).length
    starts.add(n)
  }
  return starts
}

/** what a sign is, by its dictionary label (one-word "Sentences" like "what?" count by their word) */
function roleOf(st: SignStep): 'time' | 'verb' | 'modal' | 'neg' | 'question' | 'sentence' | 'clause' | 'other' {
  if (st.kind === 'spell') {   // a fingerspelled NOT / question word still goes to the end
    return NEGATIONS.has(st.text) ? 'neg' : QUESTIONS.has(st.text) ? 'question' : 'other'
  }
  if (st.kind !== 'word') return 'other'
  const label = normalize(st.entry.english ?? st.gloss)
  const cat = st.entry.category ?? ''
  if (CLAUSE_SIGNS.has(label)) return 'clause'
  if (QUESTIONS.has(label)) return 'question'
  if (NEGATIONS.has(label)) return 'neg'
  if (TIME_FRONT.has(label)) return 'time'
  if (cat === 'Sentences' && label.includes(' ')) return 'sentence'   // a whole-sentence sign keeps its clause as is
  if (MODALS.has(label)) return 'modal'
  if (cat === 'Verbs') return 'verb'
  return 'other'
}

export function pslOrder(steps: SignStep[], at: number[], starts: Set<number>): SignStep[] {
  // split into clauses
  const clauses: SignStep[][] = []
  let cur: SignStep[] = []
  steps.forEach((st, k) => {
    const isClauseSign = roleOf(st) === 'clause'
    if (cur.length && (starts.has(at[k]) || isClauseSign)) { clauses.push(cur); cur = [] }
    cur.push(st)
    if (isClauseSign) { clauses.push(cur); cur = [] }
  })
  if (cur.length) clauses.push(cur)

  return clauses.flatMap((c) => {
    const roles = c.map(roleOf)
    if (roles.includes('sentence') || roles.includes('clause')) return c
    const time: SignStep[] = [], rest: SignStep[] = [], verbs: SignStep[] = [], modals: SignStep[] = []
    const neg: SignStep[] = [], q: SignStep[] = [], quiet: SignStep[] = []
    c.forEach((st, k) => {
      const r = roles[k]
      if (st.kind === 'drop' || st.kind === 'gap') quiet.push(st)   // nothing is played; shown after the clause
      else if (r === 'time') {
        // take "last" / "next" / "this" along with "night" / "week"
        const prev = rest[rest.length - 1]
        if (prev?.kind === 'word' && TIME_MODIFIERS.has(normalize(prev.entry.english ?? prev.gloss))) time.push(rest.pop()!)
        time.push(st)
      }
      else if (r === 'verb') verbs.push(st)
      else if (r === 'modal') modals.push(st)
      else if (r === 'neg') neg.push(st)
      else if (r === 'question') q.push(st)
      else rest.push(st)
    })
    return [...time, ...rest, ...verbs, ...modals, ...neg, ...q, ...quiet]
  })
}

/** Flatten a plan into the clip files to play, in order. */
export function planFiles(steps: SignStep[]): string[] {
  return steps.flatMap((s) => (s.kind === 'word' ? [s.entry.file] : s.kind === 'spell' ? s.letters.map((l) => l.entry.file) : []))
}
