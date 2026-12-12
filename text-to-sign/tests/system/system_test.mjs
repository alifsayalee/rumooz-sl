/**
 * System tests: the real app in a real (headless) browser, real sign library, real avatar.
 *
 *   cd tests/system && npm install && npx playwright install chromium     (once)
 *   node system_test.mjs                 starts the Vite dev server itself on port 5174, runs, stops it
 *   node system_test.mjs --url http://localhost:5173   use a server that is already running
 * Env: CHROME_PATH (use another Chromium), HEADED=1 (watch it).
 * Writes tests/results/system_results.json and screenshots in tests/results/screenshots/.
 * Needs data/clips_v4 (+ data/clips_v4_miko, data/hfad/clips) - see README step 4.
 */
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

let chromium
try { ({ chromium } = await import('playwright')) } catch { ({ chromium } = await import('playwright-core')) }

const HERE = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(HERE, '../..')
const FRONTEND = process.env.FRONTEND_DIR ?? path.join(ROOT, 'frontend')
const RESULTS = process.env.RESULTS_DIR ?? path.join(ROOT, 'tests', 'results')
const SHOTS = path.join(RESULTS, 'screenshots')
const FIX = path.join(HERE, 'fixtures')
const argUrl = process.argv.indexOf('--url')
const PORT = 5174
let BASE = argUrl > 0 ? process.argv[argUrl + 1] : `http://localhost:${PORT}`
const results = []
fs.mkdirSync(SHOTS, { recursive: true })

// ------------------------------------------------------------------ helpers
async function startServer() {
  const vite = path.join(FRONTEND, 'node_modules', 'vite', 'bin', 'vite.js')
  const p = spawn(process.execPath, [vite, '--port', String(PORT), '--strictPort'], { cwd: FRONTEND, env: { ...process.env, GROQ_API_KEY: '' } })
  let log = ''
  p.stdout.on('data', (d) => { log += d })
  p.stderr.on('data', (d) => { log += d })
  for (let i = 0; i < 120; i++) {
    try { if ((await fetch(BASE)).ok) return p } catch { /* not yet */ }
    await new Promise((r) => setTimeout(r, 500))
  }
  p.kill()
  throw new Error('Vite dev server did not start:\n' + log)
}

const ONLY = process.env.ONLY ? process.env.ONLY.split(',') : null   // e.g. ONLY=ST-02,ST-15
async function run(id, title, req, fn) {
  if (ONLY && !ONLY.includes(id)) return
  const t0 = Date.now()
  try {
    const details = (await fn()) ?? {}
    results.push({ id, title, requirements: req, result: 'PASS', seconds: (Date.now() - t0) / 1000, ...details })
    console.log(`PASS ${id} ${title}`)
  } catch (e) {
    results.push({ id, title, requirements: req, result: 'FAIL', seconds: (Date.now() - t0) / 1000, error: String(e?.message ?? e) })
    console.log(`FAIL ${id} ${title}\n     ${e?.message ?? e}`)
  }
}
const check = (ok, msg) => { if (!ok) throw new Error(msg) }

async function newPage(browser, url) {
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 } })
  const page = await ctx.newPage()
  const errors = []
  const requests = []
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()) })
  page.on('pageerror', (e) => errors.push(String(e)))
  page.on('request', (r) => requests.push({ url: r.url(), method: r.method() }))
  await page.goto(BASE + url)
  await page.waitForFunction(() => window.__psl?.seq, null, { timeout: 60_000 })   // avatar loaded
  return { ctx, page, errors, requests }
}

/** click "Sign" and time it: click -> avatar starts moving, and -> sequence finished */
async function signAndTime(page, text) {
  await page.fill('input[type=text]', text)
  return page.evaluate(async () => {
    const seq = window.__psl.seq
    const btn = [...document.querySelectorAll('button')].find((b) => b.textContent.trim() === 'Sign')
    const t0 = performance.now()
    btn.click()
    const wait = (cond, ms) => new Promise((res, rej) => {
      const tick = () => (cond() ? res(performance.now() - t0) : performance.now() - t0 > ms ? rej(new Error('timeout')) : requestAnimationFrame(tick))
      tick()
    })
    const start = await wait(() => seq.isPlaying, 15_000)
    const end = await wait(() => !seq.isPlaying, 60_000)
    return { startMs: Math.round(start), endMs: Math.round(end) }
  })
}
const chips = (page) => page.$$eval('.plan .chip', (els) => els.map((e) => [e.className.replace('chip ', ''), e.textContent.trim()]))

// ------------------------------------------------------------------ tests
const server = argUrl > 0 ? null : await startServer()
const browser = await chromium.launch({
  headless: !process.env.HEADED,
  executablePath: process.env.CHROME_PATH || undefined,
  args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--no-sandbox'],
})

try {
  const s = await newPage(browser, '/?page=letters')
  const { page } = s

  await run('ST-01', 'App opens and the avatar loads with no errors', ['FR-01', 'NFR-10'], async () => {
    check((await page.title()) !== '', 'no page')
    const bones = await page.evaluate(() => !!window.__psl.vrm.humanoid.getNormalizedBoneNode('rightIndexProximal'))
    check(bones, 'avatar has no finger bones')
    check(s.errors.length === 0, 'console errors: ' + s.errors.join(' | '))
  })

  await run('ST-02', 'Typed sentence is signed in PSL order on the avatar (fresh browser uses v4 clips)', ['FR-01', 'FR-06', 'FR-12'], async () => {
    const t = await signAndTime(page, 'I went to the hospital yesterday')
    const c = await chips(page)
    const words = c.filter(([k]) => k.startsWith('word')).map(([, w]) => w.toLowerCase())
    // PSL order: time sign first, verb last ("I" may be an HFAD sign in between)
    check(words[0] === 'yesterday' && words.at(-1) === 'went' && words.includes('hospital'), 'order: ' + words.join(' '))
    const v4 = s.requests.filter((r) => r.url.includes('/clips_v4/') && !r.url.endsWith('clips_index.json'))
    check(v4.length >= 3, `expected clips from /clips_v4/, got ${v4.length}`)
    await page.screenshot({ path: path.join(SHOTS, 'ST-02_sentence.png') })
    return { chips: c, ...t }
  })

  await run('ST-03', 'A name with no sign is fingerspelled letter by letter', ['FR-04'], async () => {
    const t = await signAndTime(page, 'Zainab')
    const c = await chips(page)
    check(c.length === 1 && c[0][0].startsWith('spell'), JSON.stringify(c))
    return { chips: c, ...t }
  })

  await run('ST-04', 'HFAD sign fills a gap and the HFAD credit is shown', ['FR-07', 'NFR-14'], async () => {
    await signAndTime(page, 'I want water')
    const c = await chips(page)
    check(c.some(([k]) => k.includes('hfad')), 'no HFAD sign used: ' + JSON.stringify(c))
    const credit = await page.locator('text=Hamza Foundation Academy for the Deaf').count()
    check(credit > 0, 'HFAD credit not shown')
    return { chips: c }
  })

  await run('ST-05', 'Speech input without a saved key asks for the key and never shows one', ['FR-09', 'NFR-09'], async () => {
    const r = await page.evaluate(async () => (await fetch('/api/speech/key')).json())
    check(r.hasKey === false, 'server says it has a key: ' + JSON.stringify(r))
    const html = await page.content()
    check(!/gsk_[A-Za-z0-9]{10,}/.test(html), 'a key-like string is in the page')
  })

  await run('ST-06', 'Response time: click "Sign" -> avatar moves, 10 new sentences (median <= 1.5 s)', ['NFR-06'], async () => {
    const lines = fs.readFileSync(path.join(FRONTEND, 'scripts', 'gloss_sentences.txt'), 'utf-8').split(/\r?\n/)
      .filter((l) => l.trim() && !l.startsWith('#')).slice(10, 20)
    const ms = []
    for (const l of lines) ms.push((await signAndTime(page, l)).startMs)
    const sorted = [...ms].sort((a, b) => a - b)
    const median = sorted[Math.floor(sorted.length / 2)]
    check(median <= 1500, `median ${median} ms`)
    return { start_ms: ms, median_ms: median, max_ms: sorted.at(-1) }
  })
  await s.ctx.close()

  // ---------------------------------------------------------------- document reader
  const d = await newPage(browser, '/?page=doc')
  const dp = d.page
  const sentencesShown = () => dp.$$eval('.sent', (els) => els.map((e) => e.textContent.trim()))
  async function upload(file) {
    await dp.setInputFiles('input[type=file][accept*=pdf]', path.join(FIX, file))
    await dp.waitForFunction(() => document.querySelectorAll('.sent').length > 0 || document.querySelector('.doc-msg'), null, { timeout: 30_000 })
  }
  const want = ['The school will be closed tomorrow.', 'Children do not need to come to class.', 'Classes start again on Monday.']
  for (const [id, file] of [['ST-07', 'notice.txt'], ['ST-08', 'notice.docx'], ['ST-09', 'notice.pdf']]) {
    await run(id, `Document reader opens a ${file.split('.').pop().toUpperCase()} file and shows its sentences`, ['FR-10'], async () => {
      await upload(file)
      const got = await sentencesShown()
      check(JSON.stringify(got) === JSON.stringify(want), 'sentences: ' + JSON.stringify(got))
      return { sentences: got }
    })
  }

  await run('ST-10', 'Document is signed sentence by sentence with the current sentence highlighted', ['FR-10'], async () => {
    const r = await dp.evaluate(async () => {
      const seq = window.__psl.seq
      const btn = document.querySelector('button.play')
      btn.click()
      const t0 = performance.now()
      while (!seq.isPlaying && performance.now() - t0 < 15000) await new Promise((r) => setTimeout(r, 30))
      return { playing: seq.isPlaying, cur: document.querySelector('.sent.cur')?.textContent?.trim() ?? null }
    })
    check(r.playing, 'avatar did not start')
    check(r.cur === 'The school will be closed tomorrow.', 'highlighted: ' + r.cur)
    await dp.screenshot({ path: path.join(SHOTS, 'ST-10_document_reader.png') })
    return r
  })

  await run('ST-11', 'Privacy: reading and signing a document sends nothing off the computer', ['NFR-08'], async () => {
    const external = d.requests.filter((r) => !r.url.startsWith(BASE) && !r.url.startsWith('data:') && !r.url.startsWith('blob:'))
    const posts = d.requests.filter((r) => r.method !== 'GET')
    check(external.length === 0, 'external requests: ' + external.map((r) => r.url).join(', '))
    check(posts.length === 0, 'non-GET requests: ' + posts.map((r) => r.url).join(', '))
    return { requests: d.requests.length }
  })

  await run('ST-12', 'Old .doc and empty files get a clear message (no crash)', ['NFR-10'], async () => {
    await dp.setInputFiles('input[type=file][accept*=pdf]', path.join(FIX, 'notice.doc'))
    await dp.waitForSelector('.doc-msg', { timeout: 10_000 })
    const m1 = (await dp.textContent('.doc-msg')).trim()
    check(/\.docx/.test(m1), m1)
    await dp.setInputFiles('input[type=file][accept*=pdf]', path.join(FIX, 'empty.txt'))
    await dp.waitForTimeout(800)
    const m2 = ((await dp.$('.doc-msg')) ? (await dp.textContent('.doc-msg')).trim() : '')
    check(m2.length > 0, 'no message for an empty file')
    check(d.errors.length === 0, 'console errors: ' + d.errors.join(' | '))
    return { doc_message: m1, empty_message: m2 }
  })

  await run('ST-13', 'A 2,000-word pasted text is ready to sign in under 3 s', ['NFR-10'], async () => {
    const text = Array.from({ length: 200 }, () => 'Children do not need to come to class tomorrow.').join(' ')
    const ms = await dp.evaluate(async (t) => {
      const b = [...document.querySelectorAll('button')].find((x) => /Paste text/.test(x.textContent))
      b.click()
      await new Promise((r) => setTimeout(r, 100))
      const ta = document.querySelector('textarea')
      const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set
      setter.call(ta, t)
      ta.dispatchEvent(new Event('input', { bubbles: true }))
      await new Promise((r) => setTimeout(r, 50))
      const t0 = performance.now()
      ;[...document.querySelectorAll('button')].find((x) => x.textContent === 'Show and sign').click()
      while (document.querySelectorAll('.sent').length < 200 && performance.now() - t0 < 10000) await new Promise((r) => setTimeout(r, 20))
      return { ms: performance.now() - t0, sentences: document.querySelectorAll('.sent').length }
    }, text)
    check(ms.sentences === 200, `${ms.sentences} sentences`)
    check(ms.ms < 3000, `${Math.round(ms.ms)} ms`)
    return { ms: Math.round(ms.ms) }
  })
  await d.ctx.close()

  // ---------------------------------------------------------------- avatar choice + server checks
  await run('ST-14', 'Choosing Miko loads Miko and the clips made for Miko\'s hands', ['FR-13'], async () => {
    const m = await newPage(browser, '/?page=letters&avatar=miko')
    await signAndTime(m.page, 'water')
    const own = m.requests.filter((r) => r.url.includes('/clips_v4_miko/') && !r.url.endsWith('clips_index.json'))
    check(own.length >= 1, 'no /clips_v4_miko/ clip requested')
    await m.page.screenshot({ path: path.join(SHOTS, 'ST-14_miko.png') })
    await m.ctx.close()
  })

  await run('ST-15', 'Clip server only serves files inside its own folder', ['NFR-09'], async () => {
    const probes = ['/clips/..%2Fclips_v3%2Fclips_index.json', '/clips_v4/..%2F..%2Fbackend%2Fconfig.py', '/videos/..%2F..%2F..%2Fbackend%2Fconfig.py']
    const leaked = []
    for (const p of probes) {
      const r = await fetch(BASE + p)
      const body = await r.text()
      if (r.ok && !/<!doctype html|<html/i.test(body)) leaked.push(`${p} -> ${r.status} ${body.slice(0, 40)}`)
    }
    check(leaked.length === 0, leaked.join(' | '))
    return { probes }
  })
} finally {
  await browser.close()
  server?.kill()
  const pass = results.filter((r) => r.result === 'PASS').length
  fs.writeFileSync(path.join(RESULTS, 'system_results.json'), JSON.stringify({ run_at: new Date().toISOString(), base: BASE, pass, fail: results.length - pass, results }, null, 1))
  console.log(`\n${pass}/${results.length} system tests passed -> ${path.join(RESULTS, 'system_results.json')}`)
  process.exitCode = pass === results.length ? 0 : 1
}
