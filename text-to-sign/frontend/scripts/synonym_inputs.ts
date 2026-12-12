// Helper for backend/tools/build_wordnet_synonyms.py: which words the app can NOT sign yet, and the sign labels.
//   node --no-warnings --import ./tests/register.mjs scripts/synonym_inputs.ts <words.txt> <out.json>
// A word counts as covered when the app already finds a sign for it (psl.org.pk label, base form, current
// synonym table, or an HFAD sign) - the same lookup the Sign player uses.
import fs from 'node:fs'
import path from 'node:path'
import { buildLookup, baseOf, FILLERS, PRONOUN_GAPS } from '../src/player/textToSigns.ts'
import { signLibrary } from '../src/signSources.ts'

const [wordsFile, outFile] = process.argv.slice(2)
const DATA = path.resolve(import.meta.dirname, '..', '..', 'data')
const read = (p: string) => JSON.parse(fs.readFileSync(p, 'utf-8'))
const psl = read(path.join(DATA, 'clips_v4', 'clips_index.json'))
const hfadFile = path.join(DATA, 'hfad', 'clips', 'clips_index.json')
const hfad = fs.existsSync(hfadFile) ? read(hfadFile) : null
const MANUAL = path.resolve(import.meta.dirname, '..', '..', 'shared', 'sign_synonyms_manual.json')
const manual = fs.existsSync(MANUAL) ? read(MANUAL).add ?? {} : {}
const lib = signLibrary(psl, hfad, manual)   // only hand-checked synonyms count as covered
const words = fs.readFileSync(wordsFile, 'utf-8').split(/\r?\n/).filter(Boolean)
const uncovered = words.filter((w) => !FILLERS.has(w) && !PRONOUN_GAPS.has(w) && !lib.lookup.phrases.has(baseOf(w, lib.lookup)))
// synonyms can only point at psl.org.pk signs (that is where signSynonyms.json is applied)
const P = buildLookup(psl)
const labels: Record<string, [string, number, string]> = {}
for (const [k, g] of P.phrases) labels[k] = [g, P.ranks.get(k) ?? 4, psl[g]?.[0]?.category ?? '']
fs.writeFileSync(outFile, JSON.stringify({ uncovered, labels }))
console.log(`${words.length} words: ${words.length - uncovered.length} already signed, ${uncovered.length} not`)
