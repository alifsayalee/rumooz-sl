/**
 * Record Waleed's avatar signing each word, as picture frames the learner page's scorer can read.
 * Step 1 of "avatar videos shown to the recogniser"; step 2 is `python -m evaluation.avatar_scores`.
 *
 *   cd text-to-sign\tests\system
 *   npm install                                  (once; uses the same Playwright as text-to-sign's system tests)
 *   npx playwright install chromium              (once)
 *   node ..\..\..\learn-to-sign\backend\evaluation\avatar_record.mjs
 *
 * Options
 *   --words <csv>   words to record. Default: learn-to-sign/results/avatar_coverage.csv if it exists,
 *                   else learn-to-sign/content/words.csv (the words tested on unseen people).
 *                   Columns used: word (or english / gloss) and model_label (or label).
 *   --out <dir>     default learn-to-sign/data/avatar_frames
 *   --avatar <name> miko (default) or jensen
 *   --url <url>     use a text-to-sign dev server that is already running (default: start one on port 5175)
 * Env: CHROME_PATH (another Chromium), HEADED=1 (watch it).
 *
 * The avatar page is text-to-sign's own (/?page=letters): the word is typed and "Sign" is pressed, exactly as a user
 * would. The avatar's clock is moved on one frame at a time, so every word is drawn at exactly 25 frames a second
 * with about half a second of rest before and after, on a light plain background.
 * Writes <out>/<model_label>/0000.jpg, 0001.jpg, ... and <out>/index.csv
 * (word, model_label, folder, how the app signed it: clip / spelled / nothing played, frames).
 * Nothing in text-to-sign is changed.
 */
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const LEARN = path.resolve(HERE, '../..')
const REPO = path.resolve(LEARN, '..')
const T2S = path.join(REPO, 'text-to-sign')
const FRONTEND = path.join(T2S, 'frontend')
const arg = (name, dflt) => { const i = process.argv.indexOf(name); return i > 0 ? process.argv[i + 1] : dflt }

// Playwright is installed in text-to-sign/tests/system (see the usage above)
const req = createRequire(path.join(T2S, 'tests', 'system', 'package.json'))
let chromium
try { ({ chromium } = req('playwright')) } catch { ({ chromium } = req('playwright-core')) }

const COVERAGE = path.join(LEARN, 'results', 'avatar_coverage.csv')
const WORDS = arg('--words', fs.existsSync(COVERAGE) ? COVERAGE : path.join(LEARN, 'content', 'words.csv'))
const OUT = path.resolve(arg('--out', path.join(LEARN, 'data', 'avatar_frames')))
const AVATAR = arg('--avatar', 'miko')
const PORT = 5175
let BASE = arg('--url', `http://localhost:${PORT}`)

/** small CSV reader: quoted fields, commas inside quotes */
function readCsv(file) {
  const text = fs.readFileSync(file, 'utf8').replace(/^﻿/, '')
  const rows = []
  let row = [], cell = '', q = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (q) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++ } else if (c === '"') q = false; else cell += c
    } else if (c === '"') q = true
    else if (c === ',') { row.push(cell); cell = '' }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++
      row.push(cell); cell = ''
      if (row.some((v) => v !== '')) rows.push(row)
      row = []
    } else cell += c
  }
  if (cell !== '' || row.length) { row.push(cell); if (row.some((v) => v !== '')) rows.push(row) }
  const [head, ...body] = rows
  return body.map((r) => Object.fromEntries(head.map((h, k) => [h.trim(), (r[k] ?? '').trim()])))
}

export function wordList(rows) {
  const seen = new Set()
  const out = []
  for (const r of rows) {
    if ('in_unseen_people_test' in r && !(Number(r.in_unseen_people_test) > 0)) continue
    const word = r.word || r.english || r.gloss
    const label = r.model_label || r.label || word
    if (!word || !label || seen.has(label)) continue
    seen.add(label)
    out.push({ word, label })
  }
  return out
}

async function startServer() {
  const vite = path.join(FRONTEND, 'node_modules', 'vite', 'bin', 'vite.js')
  if (!fs.existsSync(vite)) throw new Error(`run "npm install" in ${FRONTEND} first`)
  const p = spawn(process.execPath, [vite, '--port', String(PORT), '--strictPort'], { cwd: FRONTEND, env: { ...process.env, GROQ_API_KEY: '' } })
  let log = ''
  p.stdout.on('data', (d) => { log += d })
  p.stderr.on('data', (d) => { log += d })
  for (let i = 0; i < 120; i++) {
    try { if ((await fetch(BASE)).ok) return p } catch { /* not yet */ }
    await new Promise((r) => setTimeout(r, 500))
  }
  p.kill()
  throw new Error('text-to-sign dev server did not start:\n' + log)
}

/** Before the page loads: let the script move the avatar's clock one frame at a time, so every word is drawn at
 *  exactly 25 frames a second however slow the computer is (a slow laptop would otherwise drop frames). */
const STEPPER = () => {
  const realNow = performance.now.bind(performance)
  const realRaf = window.requestAnimationFrame.bind(window)
  let queue = []
  const step = { on: false, t: 0 }
  step.start = () => { step.t = realNow(); step.on = true }
  step.stop = () => { step.on = false; const q = queue; queue = []; for (const cb of q) realRaf(cb) }
  step.frame = (ms) => { step.t += ms; const q = queue; queue = []; for (const cb of q) cb(step.t) }
  performance.now = () => (step.on ? step.t : realNow())
  window.requestAnimationFrame = (cb) => {
    if (step.on) { queue.push(cb); return 1 }
    return realRaf((t) => (step.on ? queue.push(cb) : cb(t)))
  }
  window.__step = step
}

const FPS = 25
const REST_BEFORE = 12            // frames (about half a second) of rest before the sign
const REST_AFTER = 18             // and after it

/** One word: type it, press Sign, and save every frame the avatar draws as a jpg in <dir>. Returns how it was
 *  signed ("clip", the plan's chip classes, or "nothing played") and the number of frames. */
async function recordWord(page, word, dir) {
  await page.fill('input[type=text]', word)
  const frame = () => page.evaluate((ms) => {
    window.__step.frame(ms)
    return window.__psl.stage.renderer.domElement.toDataURL('image/jpeg', 0.92)
  }, 1000 / FPS)
  const frames = []
  await page.evaluate(() => window.__step.start())
  try {
    for (let i = 0; i < REST_BEFORE; i++) frames.push(await frame())
    await page.evaluate(() => [...document.querySelectorAll('button')].find((b) => b.textContent.trim() === 'Sign').click())
    let played = true
    try {
      await page.waitForFunction(() => window.__psl.seq.isPlaying, null, { timeout: 15_000, polling: 100 })
    } catch { played = false }
    if (played) {
      for (let i = 0; i < 60 * FPS && (await page.evaluate(() => window.__psl.seq.isPlaying)); i++) frames.push(await frame())
      for (let i = 0; i < REST_AFTER; i++) frames.push(await frame())
    }
    const how = await page.evaluate((played) => {
      if (!played) return 'nothing played'
      const chips = [...document.querySelectorAll('.plan .chip')].map((e) => e.className.replace('chip ', ''))
      return chips.some((k) => k.startsWith('word')) || !chips.length ? 'clip' : chips.join(' ')
    }, played)
    if (!played) return { how, n: 0 }
    fs.rmSync(dir, { recursive: true, force: true })
    fs.mkdirSync(dir, { recursive: true })
    frames.forEach((url, i) => fs.writeFileSync(path.join(dir, `${String(i).padStart(4, '0')}.jpg`),
      Buffer.from(url.slice(url.indexOf(',') + 1), 'base64')))
    return { how, n: frames.length }
  } finally {
    await page.evaluate(() => window.__step.stop())
  }
}

const safe = (w) => w.replace(/[^\p{L}\p{N}_-]+/gu, '_')

async function main() {
  const words = wordList(readCsv(WORDS))
  if (!words.length) throw new Error(`no words in ${WORDS}`)
  fs.mkdirSync(OUT, { recursive: true })
  console.log(`${words.length} words from ${WORDS}, avatar ${AVATAR} -> ${OUT}`)
  const server = process.argv.includes('--url') ? null : await startServer()
  const browser = await chromium.launch({
    headless: !process.env.HEADED,
    executablePath: process.env.CHROME_PATH || undefined,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--no-sandbox'],
  })
  const index = [['word', 'model_label', 'folder', 'how', 'frames']]
  try {
    const ctx = await browser.newContext({ viewport: { width: 960, height: 720 } })
    await ctx.addInitScript(STEPPER)
    const page = await ctx.newPage()
    await page.goto(`${BASE}/?page=letters&avatar=${AVATAR}&pipeline=v4`)   // v4: complete signs (Miko plays its own v4 clips when they are there)
    await page.waitForFunction(() => window.__psl?.seq, null, { timeout: 60_000, polling: 200 })
    await page.waitForTimeout(1500)
    // a light plain background, like the walls in the training videos (Jensen's own is black, and MediaPipe
    // finds no body on black); only this recording's page is changed, not text-to-sign
    await page.evaluate(() => window.__psl.stage.scene.background.set(0xeef1f5))
    for (const [i, { word, label }] of words.entries()) {
      try {
        const folder = safe(label)
        const { how, n } = await recordWord(page, word, path.join(OUT, folder))
        index.push([word, label, n ? folder : '', how, String(n)])
        console.log(`${i + 1}/${words.length} ${word}: ${how}${n ? `, ${n} frames` : ''}`)
      } catch (e) {
        index.push([word, label, '', `error: ${String(e?.message ?? e).replace(/[,\n]/g, ' ')}`, '0'])
        console.log(`${i + 1}/${words.length} ${word}: error ${e?.message ?? e}`)
      }
    }
  } finally {
    await browser.close()
    server?.kill()
    fs.writeFileSync(path.join(OUT, 'index.csv'), index.map((r) => r.map((v) => (/[",]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v)).join(',')).join('\n') + '\n')
  }
  console.log(`index -> ${path.join(OUT, 'index.csv')}`)
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  main().catch((e) => { console.error(e); process.exit(1) })
}
