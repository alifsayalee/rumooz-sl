// Small hand-made sign index for unit tests: same shape as data/clips_v4/clips_index.json,
// so every expected result can be checked by hand.
import type { ClipIndex, ClipIndexEntry } from '../src/player/types.ts'

const e = (file: string, english: string | null, category: string, extra: Partial<ClipIndexEntry> = {}): ClipIndexEntry =>
  ({ file, english, urdu: null, category, variant: 1, frames: 60, ...extra })

export function fixtureIndex(): ClipIndex {
  const idx: ClipIndex = {}
  for (const l of 'abcdefghijklmnopqrstuvwxyz') {
    idx[l] = [e(`101-english-alphabet/${l}_v1.json`, l, 'English Alphabet', { variant: 1 }),
      e(`101-english-alphabet/${l}_v2.json`, l, 'English Alphabet', { variant: 2 })]
  }
  const words: [string, string, string, Partial<ClipIndexEntry>?][] = [
    ['hello', 'hello', 'Sentences'],
    ['how are you', 'how are you', 'Sentences'],
    ['absent', 'absent', 'Adjectives'],
    ['absent minded', 'absent minded', 'Adjectives'],
    ['go', 'go', 'Verbs'],
    ['book', 'book', 'Nouns - General'],
    ['study', 'study', 'Verbs'],
    ['see', 'see', 'Verbs'],
    ['saw', 'saw', 'Carpentry'],
    ['refrigerator', 'refrigerator', 'Appliances'],
    ['water', 'water', 'Drinks', { urdu: 'پانی' }],
    ['drink', 'drink', 'Verbs'],
    ['want', 'want', 'Verbs'],
    ['understand', 'understand', 'Verbs'],
    ['not', 'not', 'Adverbs'],
    ['what', 'what', 'Pronouns'],
    ['name', 'name', 'Nouns - General'],
    ['hospital', 'hospital', 'Health and Medical Care'],
    ['yesterday', 'yesterday', 'Calendar and Time'],
    ['need', 'need', 'Verbs'],
    ['able', 'able', 'Adjectives'],
    ['can', 'can', 'Kitchen'],
    ['we', 'we / us', 'Pronouns'],
    ['use', 'use', 'Verbs'],
    ['hat', 'hat', 'Clothes and Accessories'],
    ['hate', 'hate', 'Verbs'],
    ['note', 'note', 'Nouns - General'],
    ['you', 'you', 'Pronouns'],
    ['mine', 'mine', 'Pronouns'],
    ['yours', 'yours', 'Pronouns'],
    ['friend', 'friend (male)', 'Family and Marriage'],
    ['play', 'play (game)', 'Sports and Games'],
    ['actual', 'actual / actually', 'Adjectives'],
    ['school', 'school', 'Education'],
    ['tomorrow', 'tomorrow', 'Calendar and Time'],
  ]
  for (const [g, en, cat, extra] of words) idx[g] = [e(`x/${g.replace(/ /g, '_')}.json`, en, cat, extra)]
  // a sign with two variants
  idx['house'] = [e('x/house_v1.json', 'house', 'Buildings and Places', { variant: 1 }), e('x/house_v2.json', 'house', 'Buildings and Places', { variant: 2 })]
  return idx
}

/** HFAD-like index: has words psl.org.pk lacks (i, mother), one it also has (water), a filler (is), and "went" */
export function fixtureHfad(): ClipIndex {
  const h = (file: string, english: string): ClipIndexEntry[] => [{ file, english, urdu: null, category: 'HFAD', variant: 1, frames: 50 }]
  return {
    'i(me)': h('HFAD/i(me).json', 'I / me'),
    mother: h('HFAD/mother.json', 'mother'),
    water: h('HFAD/water.json', 'water'),
    is: h('HFAD/is.json', 'is'),
    went: h('HFAD/went.json', 'went'),
  }
}

/** gloss names of the planned signs, in playing order (letters as "spell:abc") */
export function glosses(steps: { kind: string; text: string; gloss?: string }[]): string[] {
  return steps.filter((s) => s.kind === 'word' || s.kind === 'spell')
    .map((s) => (s.kind === 'word' ? s.gloss! : `spell:${s.text}`))
}
