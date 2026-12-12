// Unit tests: psl.org.pk + HFAD sign sources (src/signSources.ts). Requirement FR-07.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { clipSource, signLibrary } from '../../src/signSources.ts'
import { planSigns } from '../../src/player/textToSigns.ts'
import { fixtureHfad, fixtureIndex } from '../fixtures.ts'

const psl = fixtureIndex()
const lib = signLibrary(psl, fixtureHfad())
const files = (t: string) => planSigns(t, lib.index, lib.lookup, 1).flatMap((s: any) => (s.kind === 'word' ? [s.entry.file] : s.kind === 'spell' ? ['spell:' + s.text] : []))

test('UT-20 HFAD fills a word psl.org.pk has no sign for', () => {
  assert.deepEqual(files('mother'), ['hfad:HFAD/mother.json'])
})

test('UT-21 psl.org.pk always wins when both sources have the word', () => {
  assert.deepEqual(files('water'), ['x/water.json'])
})

test('UT-22 HFAD is not used for filler words or for words psl.org.pk signs by base form', () => {
  assert.equal(lib.lookup.phrases.has('is'), false)         // HFAD "is" (signed Urdu) left out
  assert.deepEqual(files('went'), ['x/go.json'])            // psl.org.pk GO, not HFAD "went"
  assert.equal(lib.hfadAdded, 3)                            // only i, me, mother
})

test('UT-23 a sentence mixes both sources; HFAD fills the pronoun gap', () => {
  assert.deepEqual(files('I want water'), ['hfad:HFAD/i(me).json', 'x/water.json', 'x/want.json'])
})

test('UT-24 without HFAD clips only psl.org.pk is used', () => {
  const only = signLibrary(psl, null)
  assert.equal(only.index, psl)
  assert.equal(only.hfadAdded, 0)
  assert.deepEqual(planSigns('mother', only.index, only.lookup, 1).map((s) => s.kind), ['spell'])
})

test('UT-25 HFAD clips are loaded from the HFAD folder, psl.org.pk clips from the main folder', async () => {
  const fake = (name: string) => ({ clip: async (f: string) => `${name}:${f}` }) as any
  const load = clipSource(fake('psl'), fake('hfad'))
  assert.equal(await load('x/water.json'), 'psl:x/water.json')
  assert.equal(await load('hfad:HFAD/mother.json'), 'hfad:HFAD/mother.json')
})
