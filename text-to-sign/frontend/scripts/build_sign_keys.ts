// Builds the synonym table used by text -> sign matching ("fridge" -> refrigerator).
//
// Run from text-to-sign/frontend (needs internet + the Groq key in frontend/.env.local):
//   node scripts/build_sign_keys.ts                 ask the model for synonyms (everyday categories), then build
//   node scripts/build_sign_keys.ts --all           also specialist categories (Textile, Computer, ...)
//   node scripts/build_sign_keys.ts --dry-run       show how many entries / calls, ask nothing
//   node scripts/build_sign_keys.ts --rebuild       no model calls: rebuild from saved answers + manual file
//   node scripts/build_sign_keys.ts --apply-review  fold your edits in shared/sign_synonyms_review.csv into
//                                                   shared/sign_synonyms_manual.json, then rebuild
// Options: --model openai/gpt-oss-120b  --batch 60  --clips ../data/clips_v4
//
// Files:
//   data/sign_keys_cache/batch_*.json      raw model answers (git-ignored); re-runs only ask for missing batches
//   shared/sign_synonyms_wordnet.json      offline WordNet matches (backend/tools/build_wordnet_synonyms.py):
//                                          auto ones are used, "broader" ones only listed for review
//   shared/sign_synonyms_manual.json       your checked additions/removals - always wins
//   shared/sign_synonyms_review.csv        every synonym, for review in Excel (keep = yes / no / a sign id)
//   frontend/src/player/signSynonyms.json  the final table the app uses (word -> sign id)
//
// Rules: a real dictionary label always beats a synonym; a synonym claimed by two signs goes to the one in the
// more everyday category, or, if they tie, is left out and marked "conflict" for you to choose.
import fs from 'node:fs'
import path from 'node:path'
import { normalize, buildLookup, categoryRank, FILLERS, PRONOUN_GAPS } from '../src/player/textToSigns.ts'

const HERE = import.meta.dirname
const ROOT = path.resolve(HERE, '..', '..')                       // text-to-sign/
const args = process.argv.slice(2)
const opt = (name: string, def: string) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : def }
const flag = (name: string) => args.includes(name)

const MODEL = opt('--model', 'openai/gpt-oss-120b')
const BATCH = Number(opt('--batch', '60'))
const CLIPS = path.resolve(HERE, '..', opt('--clips', '../data/clips_v4'))
const CACHE = path.join(ROOT, 'data', 'sign_keys_cache')
const MANUAL = path.join(ROOT, 'shared', 'sign_synonyms_manual.json')
const WORDNET = path.join(ROOT, 'shared', 'sign_synonyms_wordnet.json')
const REVIEW = path.join(ROOT, 'shared', 'sign_synonyms_review.csv')
const FINAL = path.join(ROOT, 'frontend', 'src', 'player', 'signSynonyms.json')
const CHAT_URL = 'https://api.groq.com/openai/v1/chat/completions'

type Index = Record<string, { english?: string | null; urdu?: string | null; category?: string | null }[]>
type Manual = { _about?: string; add: Record<string, string>; remove: string[] }
type Row = { synonym: string; gloss: string; label: string; category: string; status: string; others: string; keep: string }

const index: Index = JSON.parse(fs.readFileSync(path.join(CLIPS, 'clips_index.json'), 'utf-8'))
const labelOf = (g: string) => index[g]?.[0]?.english ?? g
const catOf = (g: string) => index[g]?.[0]?.category ?? ''
const rankOf = (g: string) => Math.min(...(index[g] ?? []).map((e) => categoryRank(e.category)))

// ------------------------------------------------------------- which entries to ask about
function entriesToAsk() {
  const out: { id: string; label: string; category: string }[] = []
  for (const [g, es] of Object.entries(index)) {
    const c = es[0]?.category ?? ''
    if (/alphabet/i.test(c) || c === 'Sentences') continue
    const label = es[0]?.english ?? g
    if (label.split(/\s+/).length > 3) continue
    if (!flag('--all') && rankOf(g) > 3) continue   // everyday categories first
    out.push({ id: g, label, category: c })
  }
  return out
}

// ------------------------------------------------------------- model calls
function groqKey(): string {
  if (process.env.GROQ_API_KEY) return process.env.GROQ_API_KEY
  const f = path.join(ROOT, 'frontend', '.env.local')
  const m = fs.existsSync(f) ? /^GROQ_API_KEY=(.+)$/m.exec(fs.readFileSync(f, 'utf-8')) : null
  if (!m?.[1].trim()) throw new Error('No Groq key: add GROQ_API_KEY=... to frontend/.env.local (or paste it in the app)')
  return m[1].trim()
}

const SYSTEM = `You help a Pakistan Sign Language app match spoken English to signs in its dictionary.
For each dictionary entry, list other words or short phrases a person in Pakistan might SAY that mean EXACTLY the same thing:
short forms (fridge), casual words (mom, kid), British/American variants (mum, flat/apartment), common Pakistani English.
Strict rules:
- Same meaning only. No broader or narrower words, no related things, no opposites, no examples of the thing.
- If the label has a qualifier in brackets, e.g. "play (game)", the synonyms must fit that meaning.
- Base forms only: no plurals, no -ing/-ed forms, no capital letters.
- Do not repeat the label. Leave the list empty when nothing fits - most entries have no synonym.
- At most 5 per entry, most common first.
Reply with JSON only: {"items":[{"id":"<id>","synonyms":["..."]}]}`

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

async function ask(key: string, batch: { id: string; label: string; category: string }[]) {
  const body = {
    model: MODEL, temperature: 0, max_completion_tokens: 8000, reasoning_effort: 'low',
    response_format: { type: 'json_object' },
    messages: [{ role: 'system', content: SYSTEM }, { role: 'user', content: JSON.stringify(batch) }],
  }
  for (let attempt = 1; attempt <= 6; attempt++) {
    const r = await fetch(CHAT_URL, { method: 'POST', headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    if (r.status === 429 || r.status >= 500) {   // rate limit / busy: wait and retry
      const wait = Math.min(90, Number(r.headers.get('retry-after')) || 10 * attempt)
      console.log(`   Groq ${r.status}, waiting ${wait}s (attempt ${attempt}/6)`)
      await sleep(wait * 1000)
      continue
    }
    const data = await r.json() as { choices?: { message?: { content?: string } }[]; error?: { message?: string } }
    if (!r.ok) throw new Error(data.error?.message ?? `Groq returned ${r.status}`)
    const text = data.choices?.[0]?.message?.content ?? ''
    const json = text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1)
    return JSON.parse(json) as { items: { id: string; synonyms: string[] }[] }
  }
  throw new Error('Groq kept rate-limiting; run the same command again later - finished batches are saved')
}

async function generate() {
  const all = entriesToAsk()
  const batches: typeof all[] = []
  for (let i = 0; i < all.length; i += BATCH) batches.push(all.slice(i, i + BATCH))
  fs.mkdirSync(CACHE, { recursive: true })
  const name = (k: number) => path.join(CACHE, `batch_${flag('--all') ? 'all' : 'everyday'}_${BATCH}_${String(k).padStart(4, '0')}.json`)
  const todo = batches.map((_, k) => k).filter((k) => !fs.existsSync(name(k)))
  console.log(`${all.length} entries -> ${batches.length} batches of ${BATCH} (${todo.length} still to ask) with ${MODEL}`)
  if (flag('--dry-run') || !todo.length) return
  const key = groqKey()
  for (const k of todo) {
    const t = Date.now()
    const res = await ask(key, batches[k])
    fs.writeFileSync(name(k), JSON.stringify({ model: MODEL, batch: batches[k].map((b) => b.id), ...res }, null, 1))
    const found = res.items.reduce((n, it) => n + (it.synonyms?.length ?? 0), 0)
    console.log(`  batch ${k + 1}/${batches.length}: ${found} synonyms (${((Date.now() - t) / 1000).toFixed(1)}s)`)
  }
}

// ------------------------------------------------------------- resolve -> final table + review CSV
function loadManual(): Manual {
  const m = fs.existsSync(MANUAL) ? JSON.parse(fs.readFileSync(MANUAL, 'utf-8')) : {}
  return { _about: m._about, add: m.add ?? {}, remove: m.remove ?? [] }
}

function build() {
  const manual = loadManual()
  const plain = buildLookup(index as any)   // real labels only: these always win
  const claims = new Map<string, Set<string>>()
  let skippedLabel = 0
  for (const f of fs.existsSync(CACHE) ? fs.readdirSync(CACHE).filter((f) => f.endsWith('.json')) : []) {
    const data = JSON.parse(fs.readFileSync(path.join(CACHE, f), 'utf-8'))
    const asked = new Set<string>(data.batch ?? [])
    for (const it of data.items ?? []) {
      if (!asked.has(it.id) || !index[it.id]) continue     // ignore ids the model made up
      for (const raw of it.synonyms ?? []) {
        const s = normalize(String(raw))
        if (!s || s.length < 2 || s.split(' ').length > 4) continue
        if (FILLERS.has(s) || PRONOUN_GAPS.has(s)) continue
        if (plain.phrases.has(s)) { skippedLabel++; continue }   // already a real label of some sign
        if (s === normalize(labelOf(it.id))) continue
        if (!claims.has(s)) claims.set(s, new Set())
        claims.get(s)!.add(it.id)
      }
    }
  }
  const removed = new Set(manual.remove.map((r) => normalize(r)))
  const final: Record<string, string> = {}
  const rows: Row[] = []
  for (const [s, ids] of [...claims].sort((a, b) => a[0].localeCompare(b[0]))) {
    const opts = [...ids].sort((a, b) => rankOf(a) - rankOf(b))
    const tie = opts.length > 1 && rankOf(opts[0]) === rankOf(opts[1])
    const pick = opts[0]
    const others = opts.slice(1).join(' | ')
    if (removed.has(s)) { rows.push({ synonym: s, gloss: pick, label: labelOf(pick), category: catOf(pick), status: 'removed', others, keep: 'no' }); continue }
    if (tie) { rows.push({ synonym: s, gloss: '', label: '', category: '', status: 'conflict', others: opts.join(' | '), keep: '' }); continue }
    final[s] = pick
    rows.push({ synonym: s, gloss: pick, label: labelOf(pick), category: catOf(pick), status: 'auto', others, keep: 'yes' })
  }
  // WordNet (offline): only for words the model did not claim; "broader" matches are suggestions, not used
  const wordnet = fs.existsSync(WORDNET) ? JSON.parse(fs.readFileSync(WORDNET, 'utf-8')).items ?? {} : {}
  for (const [w, it] of Object.entries(wordnet) as [string, { sign: string; via: string; relation: string; auto: boolean }][]) {
    const s = normalize(w)
    if (!index[it.sign] || claims.has(s) || plain.phrases.has(s)) continue
    const status = it.auto ? `wordnet: ${it.relation}` : `suggested (${it.relation})`
    if (removed.has(s)) { rows.push({ synonym: s, gloss: it.sign, label: labelOf(it.sign), category: catOf(it.sign), status: 'removed', others: `via ${it.via}`, keep: 'no' }); continue }
    if (it.auto) final[s] = it.sign
    rows.push({ synonym: s, gloss: it.sign, label: labelOf(it.sign), category: catOf(it.sign), status, others: `via ${it.via}`, keep: it.auto ? 'yes' : '' })
  }
  let badManual = 0
  for (const [w, g] of Object.entries(manual.add)) {
    const s = normalize(w)
    if (!index[g]) { console.warn(`  manual add "${w}" -> "${g}": no such sign id, skipped`); badManual++; continue }
    final[s] = g
    const row = rows.find((r) => r.synonym === s)
    if (row) Object.assign(row, { gloss: g, label: labelOf(g), category: catOf(g), status: 'manual', keep: 'yes' })
    else rows.push({ synonym: s, gloss: g, label: labelOf(g), category: catOf(g), status: 'manual', others: '', keep: 'yes' })
  }
  rows.sort((a, b) => a.synonym.localeCompare(b.synonym))
  const sorted = Object.fromEntries(Object.entries(final).sort((a, b) => a[0].localeCompare(b[0])))
  fs.writeFileSync(FINAL, JSON.stringify(sorted, null, 1) + '\n')
  const csv = (v: string) => (/[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v)
  fs.writeFileSync(REVIEW, '﻿' + ['synonym,sign_id,sign_label,category,status,other_options,keep',
    ...rows.map((r) => [r.synonym, r.gloss, r.label, r.category, r.status, r.others, r.keep].map(csv).join(','))].join('\n') + '\n')
  const count = (st: string) => rows.filter((r) => r.status === st).length
  const wn = rows.filter((r) => r.status.startsWith('wordnet')).length, sug = rows.filter((r) => r.status.startsWith('suggested')).length
  console.log(`\nSynonym table: ${Object.keys(sorted).length} in use (${count('auto')} generated, ${wn} WordNet, ${count('manual')} manual), ` +
    `${sug} WordNet suggestions waiting for review, ` +
    `${count('conflict')} conflicts to choose, ${count('removed')} removed, ${skippedLabel} skipped (already a real label)` +
    (badManual ? `, ${badManual} bad manual entries` : ''))
  console.log(`  app table:  ${path.relative(ROOT, FINAL)}\n  review:     ${path.relative(ROOT, REVIEW)}  (keep = yes / no / a sign id, then --apply-review)`)
}

// ------------------------------------------------------------- review CSV -> manual file
function parseCsv(text: string): string[][] {
  const rows: string[][] = []
  let row: string[] = [], cell = '', q = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (q) { if (c === '"' && text[i + 1] === '"') { cell += '"'; i++ } else if (c === '"') q = false; else cell += c }
    else if (c === '"') q = true
    else if (c === ',' || c === ';') { row.push(cell); cell = '' }   // Excel may save with ; in some locales
    else if (c === '\n') { row.push(cell.replace(/\r$/, '')); rows.push(row); row = []; cell = '' }
    else cell += c
  }
  if (cell || row.length) { row.push(cell); rows.push(row) }
  return rows
}

function applyReview() {
  if (!fs.existsSync(REVIEW)) throw new Error(`No review file yet: ${REVIEW}`)
  const manual = loadManual()
  const current: Record<string, string> = fs.existsSync(FINAL) ? JSON.parse(fs.readFileSync(FINAL, 'utf-8')) : {}
  const [head, ...rows] = parseCsv(fs.readFileSync(REVIEW, 'utf-8').replace(/^﻿/, ''))
  const col = (n: string) => head.indexOf(n)
  let added = 0, removedN = 0
  for (const r of rows) {
    const s = normalize(r[col('synonym')] ?? ''), keep = (r[col('keep')] ?? '').trim(), id = (r[col('sign_id')] ?? '').trim()
    if (!s) continue
    if (/^no$/i.test(keep)) {
      delete manual.add[s]
      if (!manual.remove.includes(s)) { manual.remove.push(s); removedN++ }
    } else if (keep && !/^yes$/i.test(keep) && index[keep]) {   // a sign id written in "keep": choose that sign
      manual.add[s] = keep; manual.remove = manual.remove.filter((x) => x !== s); added++
    } else if (/^yes$/i.test(keep) && id && index[id] && (!/^(auto|wordnet)/.test(r[col('status')] ?? '') || current[s] !== id)) {
      manual.add[s] = id; manual.remove = manual.remove.filter((x) => x !== s); added++   // chosen, or sign_id edited
    }
  }
  manual.remove.sort()
  fs.writeFileSync(MANUAL, JSON.stringify({ _about: manual._about, add: Object.fromEntries(Object.entries(manual.add).sort()), remove: manual.remove }, null, 2) + '\n')
  console.log(`Review applied: ${added} added/chosen, ${removedN} removed -> ${path.relative(ROOT, MANUAL)}`)
}

// ------------------------------------------------------------- main
try {
  if (flag('--apply-review')) applyReview()
  else if (!flag('--rebuild')) await generate()
  if (!flag('--dry-run')) build()
} catch (e) {
  console.error(`\nStopped: ${(e as Error).message}`)
  process.exit(1)
}
