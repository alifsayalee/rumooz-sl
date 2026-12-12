// Unit tests: text -> list of signs (src/player/textToSigns.ts). Requirements FR-01..FR-06, FR-08, NFR-10.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { buildLookup, normalize, planFiles, planSigns } from '../../src/player/textToSigns.ts'
import { fixtureIndex, glosses } from '../fixtures.ts'

const idx = fixtureIndex()
const lookup = buildLookup(idx, { fridge: 'refrigerator', water: 'drink', foo: 'no-such-gloss' })
const plan = (t: string, opts = {}, variant = 1) => planSigns(t, idx, lookup, variant, opts)
const g = (t: string, opts = {}) => glosses(plan(t, opts))

test('UT-01 normalize: case, contractions, possessives, punctuation, Urdu marks', () => {
  assert.equal(normalize("Don't"), 'do not')
  assert.equal(normalize("can't"), 'can not')
  assert.equal(normalize('It’s'), 'it is')            // curly apostrophe
  assert.equal(normalize("Ali's book"), 'ali book')   // possessive dropped
  assert.equal(normalize('Hello,   World!!'), 'hello world')
  assert.equal(normalize('well-known'), 'well known')
  assert.equal(normalize('پَانی'), 'پانی')            // zabar removed
  assert.equal(normalize('ي'), 'ی')                   // Arabic yeh -> Urdu yeh
})

test('UT-02 longest dictionary phrase wins ("absent minded" = one sign)', () => {
  assert.deepEqual(g('He is absent minded'), ['absent minded'])
  assert.deepEqual(g('How are you?'), ['how are you'])          // whole-sentence sign
})

test('UT-03 inflected words use the base-form sign', () => {
  const s = plan('went')[0]
  assert.equal(s.kind, 'word'); assert.equal((s as any).gloss, 'go'); assert.equal((s as any).via, 'base form')
  assert.deepEqual(g('books'), ['book'])
  assert.deepEqual(g('studies'), ['study'])
  assert.deepEqual(g('saw'), ['see'])        // the Carpentry "saw" is not used for the verb
  assert.deepEqual(g('actually'), ['actual'])  // "actual / actually" label
  assert.deepEqual(g('play'), ['play'])        // "play (game)" label
})

test('UT-04 synonyms map to a sign; a real dictionary label always beats a synonym', () => {
  const s = plan('fridge')[0] as any
  assert.equal(s.gloss, 'refrigerator'); assert.equal(s.via, 'synonym')
  assert.deepEqual(g('water'), ['water'])              // synonym water->drink ignored
  assert.equal(lookup.phrases.has('foo'), false)       // synonym to a missing sign ignored
})

test('UT-05 words with no sign are fingerspelled letter by letter', () => {
  const s = plan('Ali')[0] as any
  assert.equal(s.kind, 'spell')
  assert.deepEqual(s.letters.map((l: any) => l.letter), ['a', 'l', 'i'])
  const r = plan('R2D2')[0] as any
  assert.deepEqual(r.letters.map((l: any) => l.letter), ['r', 'd'])
  assert.deepEqual(r.missing, ['2', '2'])              // reported, not silently lost
})

test('UT-06 filler words with no sign are left out (and kept when the option is off)', () => {
  const steps = plan('the book is')
  assert.deepEqual(steps.map((s) => s.kind), ['word', 'drop', 'drop'])   // drops shown after the clause
  assert.deepEqual(g('the book is', { dropFillers: false }), ['spell:the', 'book', 'spell:is'])
})

test('UT-07 pronouns with no sign are gaps, not fingerspelled; my -> MINE', () => {
  assert.deepEqual(plan('I').map((s) => s.kind), ['gap'])
  assert.deepEqual(plan('me').map((s) => s.kind), ['gap'])
  assert.deepEqual(g('my book'), ['mine', 'book'])
})

test('UT-08 helper "do" is dropped ("Do you understand?")', () => {
  assert.deepEqual(g('Do you understand?'), ['you', 'understand'])
})

test('UT-09 "have to" is signed NEED; modal "can" is signed ABLE', () => {
  assert.deepEqual(g('I have to go'), ['go', 'need'])
  assert.deepEqual(g('I can go'), ['go', 'able'])
})

test('UT-10 PSL word order: time first, verb last, want/need after the verb, NOT and question word last', () => {
  assert.deepEqual(g('I went to the hospital yesterday.'), ['yesterday', 'hospital', 'go'])
  assert.deepEqual(g('I want to drink water'), ['water', 'drink', 'want'])
  assert.deepEqual(g("I don't understand"), ['understand', 'not'])
  assert.deepEqual(g('What is your name?'), ['yours', 'name', 'what'])
})

test('UT-11 PSL order can be switched off (English order kept)', () => {
  assert.deepEqual(g('I went to the hospital yesterday.', { pslOrder: false }), ['go', 'hospital', 'yesterday'])
})

test('UT-12 each sentence/clause is reordered on its own', () => {
  assert.deepEqual(g('I want water. I went to school yesterday.'), ['water', 'want', 'yesterday', 'school', 'go'])
})

test('UT-13 label clashes: everyday category beats specialist, exact label beats bracketed one', () => {
  const e = (file: string, english: string, category: string) => [{ file, english, category, variant: 1, frames: 10 }]
  const l = buildLookup({ bank_a: e('a', 'bank', 'Banking'), bank_b: e('b', 'bank', 'Nouns - General'),
    pal_x: e('c', 'buddy (male)', 'Verbs'), buddy_y: e('d', 'buddy', 'Carpentry') })
  assert.equal(l.phrases.get('bank'), 'bank_b')
  assert.equal(l.phrases.get('buddy'), 'buddy_y')
})

test('UT-14 one-handed / two-handed variant is chosen when the sign has both', () => {
  assert.equal((plan('house', {}, 2)[0] as any).entry.file, 'x/house_v2.json')
  assert.equal((plan('house', {}, 1)[0] as any).entry.file, 'x/house_v1.json')
  assert.equal((plan('house', {}, 3)[0] as any).entry.file, 'x/house_v1.json')   // missing variant -> first
  assert.match((plan('ali', {}, 2)[0] as any).letters[0].entry.file, /_v2\.json$/)
})

test('UT-15 Urdu text is matched to the Urdu label', () => {
  assert.deepEqual(g('پانی'), ['water'])
  assert.deepEqual(g('پَانی'), ['water'])
})

test('UT-16 plan -> clip files in playing order', () => {
  assert.deepEqual(planFiles(plan('hello Ali')),
    ['x/hello.json', '101-english-alphabet/a_v1.json', '101-english-alphabet/l_v1.json', '101-english-alphabet/i_v1.json'])
  assert.deepEqual(g("let's go"), ['we', 'go'])
})

test('UT-17 empty, symbol-only and emoji input give an empty plan (no crash)', () => {
  for (const t of ['', '   ', '!!! ???', '😀😀', '\n\t']) assert.deepEqual(plan(t), [])
})

test('UT-18 a 5,000-word text is planned in under 1 second', () => {
  const text = Array.from({ length: 500 }, () => 'I went to the hospital yesterday and I want water').join('. ')
  const t0 = performance.now()
  const steps = plan(text)
  const ms = performance.now() - t0
  assert.ok(steps.length > 3000)
  assert.ok(ms < 1000, `took ${ms.toFixed(0)} ms`)
})

test('UT-19 regression D-08: suffix stripping does not turn words into a different sign', () => {
  assert.deepEqual(g('using'), ['use'])      // was US
  assert.deepEqual(g('used'), ['use'])       // was US
  assert.deepEqual(g('uses'), ['use'])       // was US
  assert.deepEqual(g('hated'), ['hate'])     // was HAT
  assert.deepEqual(g('notes'), ['note'])     // was NOT
  assert.deepEqual(g('wing'), ['spell:wing'])   // was WE
})
