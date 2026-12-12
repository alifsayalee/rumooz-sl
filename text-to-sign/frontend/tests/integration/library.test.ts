// Integration tests: text -> signs on the REAL sign library (data/clips_v4 + data/hfad/clips).
// Skipped when data/ is not on this computer. Requirements FR-01, FR-07, FR-10, NFR-01.
// Writes ../../tests/results/coverage.json for the test report.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { FILLERS, PRONOUN_GAPS, buildLookup, planFiles, planSigns } from '../../src/player/textToSigns.ts'
import { signLibrary } from '../../src/signSources.ts'
import { coverage, planSentence, toSentences } from '../../src/document/readAlong.ts'
import { textParagraphs } from '../../src/document/extractText.ts'

const HERE = import.meta.dirname
const DATA = path.resolve(HERE, '../../../data')
const V4 = path.join(DATA, 'clips_v4')
const HFAD = path.join(DATA, 'hfad', 'clips')
const has = fs.existsSync(path.join(V4, 'clips_index.json'))
const skip = has ? false : 'data/clips_v4 not found (README step 4)'
const read = (p: string) => JSON.parse(fs.readFileSync(p, 'utf-8'))
const RESULTS = path.resolve(HERE, '../../../tests/results')

const sentences = fs.readFileSync(path.resolve(HERE, '../../scripts/gloss_sentences.txt'), 'utf-8')
  .split(/\r?\n/).map((s) => s.trim()).filter((s) => s && !s.startsWith('#'))
const paragraphs = textParagraphs(fs.readFileSync(path.join(HERE, '../data/everyday_paragraphs.txt'), 'utf-8'))

/** share of kept words (not dropped fillers) signed as whole signs, from psl.org.pk and HFAD */
function measure(index: any, lookup: any, texts: string[]) {
  const plans = toSentences(texts).map((s) => planSentence(s, index, lookup, { variant: 1, dropFillers: true, pslOrder: true }))
  const c = coverage(plans)
  const kept = c.words - c.drop
  return { ...c, kept, signedPct: +(100 * (c.sign + c.hfad) / kept).toFixed(1), spelledPct: +(100 * c.spell / kept).toFixed(1),
    gapPct: +(100 * c.gap / kept).toFixed(1), files: plans.flatMap((p) => p.files) }
}
const out: Record<string, unknown> = {}

test('IT-10 everyday sentences: at least 75% of words are signed as whole signs (psl.org.pk only)', { skip }, () => {
  const index = read(path.join(V4, 'clips_index.json'))
  const lookup = buildLookup(index, read(path.join(HERE, '../../src/player/signSynonyms.json')))
  const m = measure(index, lookup, sentences)
  out.sentences_psl = { ...m, files: undefined, sentences: sentences.length }
  assert.ok(m.signedPct >= 75, `${m.signedPct}% signed`)
})

test('IT-11 with HFAD filling the gaps, coverage goes up and pronoun gaps go down', { skip: skip || (!fs.existsSync(path.join(HFAD, 'clips_index.json')) && 'no HFAD clips') }, () => {
  const syn = read(path.join(HERE, '../../src/player/signSynonyms.json'))
  const psl = read(path.join(V4, 'clips_index.json'))
  const lib = signLibrary(psl, read(path.join(HFAD, 'clips_index.json')), syn)
  const only = measure(psl, buildLookup(psl, syn), sentences)
  const both = measure(lib.index, lib.lookup, sentences)
  out.sentences_psl_hfad = { ...both, files: undefined, hfad_words_added: lib.hfadAdded }
  assert.ok(both.signedPct >= only.signedPct)
  assert.ok(both.gap < only.gap)
})

test('IT-12 everyday paragraphs (document reader): at least 75% signed, every planned clip exists', { skip }, () => {
  const syn = read(path.join(HERE, '../../src/player/signSynonyms.json'))
  const psl = read(path.join(V4, 'clips_index.json'))
  const hfadIdx = fs.existsSync(path.join(HFAD, 'clips_index.json')) ? read(path.join(HFAD, 'clips_index.json')) : null
  const lib = signLibrary(psl, hfadIdx, syn)
  const m = measure(lib.index, lib.lookup, paragraphs)
  out.paragraphs_psl_hfad = { ...m, files: undefined, paragraphs: paragraphs.length }
  assert.ok(m.signedPct >= 75, `${m.signedPct}% signed`)
  const missing = m.files.filter((f) => !fs.existsSync(f.startsWith('hfad:') ? path.join(HFAD, f.slice(5)) : path.join(V4, f)))
  assert.deepEqual(missing, [])
})

test('IT-14 everyday words with no sign of their own use a sign with the same meaning', { skip }, () => {
  const syn = read(path.join(HERE, '../../src/player/signSynonyms.json'))
  const psl = read(path.join(V4, 'clips_index.json'))
  const lib = signLibrary(psl, fs.existsSync(path.join(HFAD, 'clips_index.json')) ? read(path.join(HFAD, 'clips_index.json')) : null, syn)
  const words = (t: string) => planSigns(t, lib.index, lib.lookup, 1).filter((s: any) => s.kind === 'word').map((s: any) => s.gloss)
  const cases: [string, string][] = [
    ['I am going to get cash', 'money'], ['I want to purchase a couch', 'buy'], ['I want to purchase a couch', 'sofa'],
    ['my granny is in the infirmary', 'hospital'], ['a huge automobile', 'car'], ['thanks', 'thank-you'],
    ['the payment is late', 'pay-money'], ['a large house', 'big'], ['call the police', 'police-officer'],
  ]
  const missed = cases.filter(([t, g]) => !words(t).includes(g)).map(([t, g]) => `${t} (no ${g})`)
  assert.deepEqual(missed, [])
})

test('IT-15 the synonym table is safe: every target sign exists, no synonym hides a real sign, fillers or pronouns', { skip }, () => {
  const syn: Record<string, string> = read(path.join(HERE, '../../src/player/signSynonyms.json'))
  const psl = read(path.join(V4, 'clips_index.json'))
  const plain = buildLookup(psl)
  const bad = Object.entries(syn).filter(([w, g]) => !psl[g] || plain.phrases.has(w) || FILLERS.has(w) || PRONOUN_GAPS.has(w))
  assert.deepEqual(bad, [])
  const manual = read(path.resolve(HERE, '../../../shared/sign_synonyms_manual.json'))
  const removedButUsed = (manual.remove as string[]).filter((w) => w in syn && !(w in manual.add))
  assert.deepEqual(removedButUsed, [])
  out.synonyms = { in_use: Object.keys(syn).length }
})

test('IT-13 every letter a-z can be fingerspelled in both alphabets (one- and two-handed)', { skip }, () => {
  const index = read(path.join(V4, 'clips_index.json'))
  const lookup = buildLookup(index)
  for (const v of [1, 2]) {
    const files = planFiles(planSigns('abcdefghijklmnopqrstuvwxyz', index, lookup, v))
    assert.equal(files.length, 26)
    assert.ok(files.every((f) => fs.existsSync(path.join(V4, f))))
  }
  fs.mkdirSync(RESULTS, { recursive: true })
  fs.writeFileSync(path.join(RESULTS, 'coverage.json'), JSON.stringify({ measured_at: new Date().toISOString(), ...out }, null, 1))
})
