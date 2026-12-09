// Text -> sign mapping report on everyday sentences, using the real clip index.
// Run from text-to-sign/frontend:   node scripts/eval_gloss.ts [clips_dir] [--verbose] [--english-order] [--no-synonyms]
// (Node 22.18+ runs .ts files directly.) Default clips_dir: ../data/clips_v4
import fs from 'node:fs'
import path from 'node:path'
import { buildLookup, planSigns } from '../src/player/textToSigns.ts'

const args = process.argv.slice(2)
const verbose = args.includes('--verbose')
const pslOrder = !args.includes('--english-order')
const dir = path.resolve(import.meta.dirname, '..', args.find((a) => !a.startsWith('--')) ?? '../data/clips_v4')
const index = JSON.parse(fs.readFileSync(path.join(dir, 'clips_index.json'), 'utf-8'))
const synonyms = JSON.parse(fs.readFileSync(path.join(import.meta.dirname, '..', 'src', 'player', 'signSynonyms.json'), 'utf-8'))
const lookup = buildLookup(index, args.includes('--no-synonyms') ? {} : synonyms)
const sentences = fs.readFileSync(path.join(import.meta.dirname, 'gloss_sentences.txt'), 'utf-8')
  .split(/\r?\n/).map((s) => s.trim()).filter((s) => s && !s.startsWith('#'))

let syn = 0, words = 0, signed = 0, spelled = 0, letters = 0, dropped = 0, whole = 0, gaps = 0
for (const s of sentences) {
  const steps = planSigns(s, index, lookup, 1, { pslOrder }) as any[]
  const parts = steps.map((st) => {
    if (st.kind === 'word') {
      const n = st.text.split(' ').length
      words += n; signed += n
      if (st.via === 'synonym') { syn++; return `${st.gloss.toUpperCase().replace(/ /g, '_')}(<-${st.text})` }
      if (index[st.gloss]?.[0]?.category === 'Sentences' && st.text.includes(' ')) whole++
      return st.gloss.toUpperCase().replace(/ /g, '_')
    }
    if (st.kind === 'drop') { dropped++; return `(${st.text})` }
    if (st.kind === 'gap') { gaps++; words++; return `[${st.text} - no sign]` }
    words++; spelled++; letters += st.letters.length
    return `${st.text.split('').join('-').toUpperCase()}${st.text.length === 1 ? '(spelled)' : ''}`
  })
  if (verbose) console.log(`${s}\n    ${parts.join('  ')}`)
}
const pct = (a: number, b: number) => `${Math.round((100 * a) / Math.max(b, 1))}%`
console.log(`\n${sentences.length} sentences | words kept: ${words} | signed as words: ${signed} (${pct(signed, words)}) | ` +
  `fingerspelled words: ${spelled} (${pct(spelled, words)}), ${letters} letter clips | dropped fillers: ${dropped} | ` +
  `via synonym: ${syn} | pronouns with no sign: ${gaps} | whole-sentence signs: ${whole} | order: ${pslOrder ? 'PSL' : 'English'}`)
