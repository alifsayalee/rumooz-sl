// Unit tests: document text -> sentences -> signs with word highlighting (src/document/readAlong.ts). FR-10.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { coverage, planSentence, sliceSentence, toSentences, tokenKind } from '../../src/document/readAlong.ts'
import { textParagraphs, wordLike, ocrLinesToParagraphs } from '../../src/document/extractText.ts'
import { buildLookup } from '../../src/player/textToSigns.ts'
import { fixtureIndex } from '../fixtures.ts'

const idx = fixtureIndex()
const lookup = buildLookup(idx)
const opts = { variant: 1, dropFillers: true, pslOrder: true }

test('UT-30 paragraphs are split into sentences, keeping the paragraph number', () => {
  const s = toSentences(['Hello there. How are you? I am fine.', 'Second paragraph.'])
  assert.deepEqual(s.map((x) => x.text), ['Hello there.', 'How are you?', 'I am fine.', 'Second paragraph.'])
  assert.deepEqual(s.map((x) => x.para), [0, 0, 0, 1])
  assert.deepEqual(s.map((x) => x.id), [0, 1, 2, 3])
})

test('UT-31 a very long sentence (85 words) is cut into pieces of at most 30 words', () => {
  const long = Array.from({ length: 85 }, (_, i) => `w${i}`).join(' ')
  const s = toSentences([long])
  assert.deepEqual(s.map((x) => x.tokens.length), [30, 30, 25])
})

test('UT-32 every document word maps to the normalized words it became ("don\'t" = 2 words)', () => {
  const [s] = toSentences(["I don't know."])
  assert.equal(s.aligned, true)
  assert.deepEqual(s.tokens.map((t) => [t.text, t.w0, t.w1]), [['I', 0, 1], ["don't", 1, 3], ['know.', 3, 4]])
})

test('UT-33 each sign knows which words it came from, so the right word is highlighted', () => {
  const [s] = toSentences(['I went to the hospital yesterday.'])
  const p = planSentence(s, idx, lookup, opts)
  const shown = p.steps.map((st, k) => [st.kind === 'word' ? (st as any).gloss : st.kind, p.ranges[k]])
  assert.deepEqual(shown.filter(([g]) => !['drop', 'gap'].includes(g as string)),
    [['yesterday', [5, 6]], ['hospital', [4, 5]], ['go', [1, 2]]])
  assert.deepEqual(p.wordKind, ['gap', 'sign', 'drop', 'drop', 'sign', 'sign'])
  assert.deepEqual(p.files, ['x/yesterday.json', 'x/hospital.json', 'x/go.json'])
  assert.equal(tokenKind(s.tokens[1], p), 'sign')
  assert.deepEqual(coverage([p]), { words: 6, sign: 3, hfad: 0, spell: 0, drop: 2, gap: 1 })
})

test('UT-34 clicking a word starts signing from that word', () => {
  const [s] = toSentences(['I went to the hospital yesterday.'])
  const { sub, offset } = sliceSentence(s, 2)
  assert.equal(sub.text, 'to the hospital yesterday.')
  assert.equal(offset, 2)
})

test('UT-35 pasted / .txt text: blank lines separate paragraphs, single line breaks are joined', () => {
  assert.deepEqual(textParagraphs('Line one\nstill one.\r\n\r\nPara two.\n\n\n  '), ['Line one still one.', 'Para two.'])
  assert.deepEqual(textParagraphs(''), [])
})

test('UT-36 OCR clean-up keeps real text lines and drops photo noise', () => {
  assert.equal(wordLike('The children are playing'), true)
  assert.equal(wordLike("\\ EN \\ \\ NE NN a \\ WN 0"), false)
  const r = ocrLinesToParagraphs([
    { text: 'Deaf people in Pakistan', confidence: 92, y0: 0, y1: 20 },
    { text: 'use sign language.', confidence: 90, y0: 22, y1: 42 },
    { text: "= 3 Sy 'W", confidence: 30, y0: 60, y1: 80 },
    { text: 'Farmers use tractor-', confidence: 91, y0: 100, y1: 120 },
    { text: 'trolleys here.', confidence: 88, y0: 122, y1: 142 },
  ])
  assert.deepEqual(r.paragraphs, ['Deaf people in Pakistan use sign language.', 'Farmers use tractor-trolleys here.'])   // word broken at line end is joined
  assert.equal(r.skipped, 1)
})
