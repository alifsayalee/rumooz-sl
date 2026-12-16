// Unit tests: speech -> English server route (vite.speech.ts), with Groq replaced by a fake.
// Requirements FR-09, NFR-09 (key never reaches the browser), NFR-10 (bad input handled).
import { test, beforeEach, after } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { Readable } from 'node:stream'
import { looksUntranslated, speechApi } from '../../vite.speech.ts'

const KEY = 'gsk_TEST_ONLY_0123456789abcdefghij'
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'speech-'))   // empty folder: the real .env.local is never read
const realFetch = globalThis.fetch
const savedEnv = process.env.GROQ_API_KEY
after(() => { globalThis.fetch = realFetch; if (savedEnv === undefined) delete process.env.GROQ_API_KEY; else process.env.GROQ_API_KEY = savedEnv })

const routes: Record<string, (req: any, res: any) => Promise<void> | void> = {}
const plugin: any = speechApi()
plugin.configResolved({ envDir: tmp, root: tmp, mode: 'test' })
plugin.configureServer({ middlewares: { use: (r: string, fn: any) => { routes[r] = fn } } })

/** call a route like the dev server would; returns { status, body } */
function call(route: string, method: string, body: Buffer | string = Buffer.alloc(0), headers: Record<string, string> = {}) {
  const req: any = Readable.from(body.length ? [Buffer.from(body)] : [])
  Object.assign(req, { method, url: '/', headers })
  return new Promise<{ status: number; body: any; raw: string }>((resolve) => {
    const res: any = { statusCode: 200, headersSent: false, setHeader() {},
      end(s: string) { this.headersSent = true; resolve({ status: this.statusCode, body: JSON.parse(s), raw: s }) } }
    routes[route](req, res)
  })
}

let groq: string[] = []
/** fake Groq: whisper answer, optional chat (translation) answer */
function fakeGroq(whisper: { status?: number; text?: string; throws?: boolean }, chat?: string) {
  groq = []
  globalThis.fetch = (async (url: string) => {
    groq.push(String(url))
    if (whisper.throws) throw new Error('network down')
    if (String(url).includes('/audio/')) {
      return new Response(JSON.stringify(whisper.status && whisper.status >= 400 ? { error: { message: 'bad key' } } : { text: whisper.text }),
        { status: whisper.status ?? 200 })
    }
    return new Response(JSON.stringify({ choices: [{ message: { content: chat } }] }), { status: 200 })
  }) as typeof fetch
}
beforeEach(() => { process.env.GROQ_API_KEY = KEY })
const audio = Buffer.from('fake-webm-audio-bytes')

test('UT-60 Whisper output that is still Urdu is detected', () => {
  assert.equal(looksUntranslated('یہ کہاں ہے'), true)
  assert.equal(looksUntranslated('bathroom kahan hai'), true)
  assert.equal(looksUntranslated('Where is the bathroom?'), false)
  assert.equal(looksUntranslated(''), false)
})

test('UT-61 English speech: the text comes back as is', async () => {
  fakeGroq({ text: 'Where is the bathroom?' })
  const r = await call('/api/speech', 'POST', audio, { 'content-type': 'audio/webm' })
  assert.equal(r.status, 200)
  assert.equal(r.body.text, 'Where is the bathroom?')
  assert.equal(groq.length, 1)
})

test('UT-62 Roman Urdu left untranslated by Whisper is translated once more', async () => {
  fakeGroq({ text: 'bathroom kahan hai' }, 'Where is the bathroom?')
  const r = await call('/api/speech', 'POST', audio, { 'content-type': 'audio/webm' })
  assert.equal(r.body.text, 'Where is the bathroom?')
  assert.equal(r.body.original, 'bathroom kahan hai')
  assert.equal(groq.length, 2)
})

test('UT-63 the API key is never sent to the browser', async () => {
  const r = await call('/api/speech/key', 'GET')
  assert.deepEqual(r.body, { hasKey: true, fromEnv: true })
  assert.equal(r.raw.includes(KEY), false)
})

test('UT-64 bad requests get clear errors: no key, no audio, over 25 MB, wrong method, Groq down', async () => {
  fakeGroq({ text: 'x' })
  delete process.env.GROQ_API_KEY
  let r = await call('/api/speech', 'POST', audio)
  assert.equal(r.status, 401); assert.equal(r.body.needKey, true)
  process.env.GROQ_API_KEY = KEY
  r = await call('/api/speech', 'POST')
  assert.equal(r.status, 400)
  r = await call('/api/speech', 'POST', Buffer.alloc(26 * 1024 * 1024))
  assert.equal(r.status, 413)
  r = await call('/api/speech', 'GET')
  assert.equal(r.status, 405)
  assert.equal(groq.length, 0)            // none of these reached Groq
  fakeGroq({ throws: true })
  r = await call('/api/speech', 'POST', audio)
  assert.equal(r.status, 502)
  fakeGroq({ status: 401 })
  r = await call('/api/speech', 'POST', audio)
  assert.equal(r.status, 401); assert.equal(r.body.needKey, true)
})

test('UT-65 a pasted key that is not a Groq key is refused before anything is saved', async () => {
  delete process.env.GROQ_API_KEY
  fakeGroq({ text: 'x' })
  const r = await call('/api/speech/key', 'POST', JSON.stringify({ key: 'hello' }))
  assert.equal(r.status, 400)
  assert.equal(groq.length, 0)
  assert.equal(fs.existsSync(path.join(tmp, '.env.local')), false)
})

// ---- typed text (POST /api/text), FR-17
/** fake Groq chat: one answer (status + content), or a network failure; records each request body */
let sent: any[] = []
function fakeChat(answer: { status?: number; content?: string; throws?: boolean }) {
  groq = []; sent = []
  globalThis.fetch = (async (url: string, init?: RequestInit) => {
    groq.push(String(url)); sent.push(JSON.parse(String(init?.body ?? '{}')))
    if (answer.throws) throw new Error('network down')
    const st = answer.status ?? 200
    return new Response(JSON.stringify(st >= 400 ? { error: { message: 'Rate limit reached. Please try again in 7.5s' } }
      : { choices: [{ message: { content: answer.content } }] }), { status: st })
  }) as typeof fetch
}

test('UT-82 typed text goes to the Groq text model and comes back as English (Roman Urdu, Urdu, typos)', async () => {
  fakeChat({ content: '"I am going to the hospital tomorrow."' })
  const r = await call('/api/text', 'POST', JSON.stringify({ text: 'main kal hospital ja raha hoon' }))
  assert.equal(r.status, 200)
  assert.equal(r.body.english, 'I am going to the hospital tomorrow.')   // quotes stripped
  assert.equal(r.body.original, 'main kal hospital ja raha hoon')
  assert.equal(groq.length, 1)
  assert.match(groq[0], /chat\/completions$/)
  assert.equal(sent[0].messages[1].content, 'main kal hospital ja raha hoon')
  assert.match(sent[0].messages[0].content, /Pakistan Sign Language/)    // the typed-text prompt, not the speech one
  assert.equal(r.raw.includes(KEY), false)                                  // NFR-09: key never in the reply
})

test('UT-83 typed-text route errors come back at once, so the browser can sign the typed text instead', async () => {
  fakeChat({ content: 'x' })
  delete process.env.GROQ_API_KEY
  let r = await call('/api/text', 'POST', JSON.stringify({ text: 'hello' }))
  assert.equal(r.status, 401); assert.equal(r.body.needKey, true)
  process.env.GROQ_API_KEY = KEY
  r = await call('/api/text', 'POST', JSON.stringify({ text: '   ' }))
  assert.equal(r.status, 400)
  r = await call('/api/text', 'POST', 'not json')
  assert.equal(r.status, 400)
  r = await call('/api/text', 'POST', JSON.stringify({ text: 'a'.repeat(2001) }))
  assert.equal(r.status, 413)
  r = await call('/api/text', 'GET')
  assert.equal(r.status, 405)
  assert.equal(groq.length, 0)            // none of these reached Groq
  fakeChat({ status: 429 })
  const t0 = Date.now()
  r = await call('/api/text', 'POST', JSON.stringify({ text: 'hello' }))
  assert.equal(r.status, 429); assert.ok(Date.now() - t0 < 1000, 'no waiting on the rate limit')
  fakeChat({ throws: true })
  r = await call('/api/text', 'POST', JSON.stringify({ text: 'hello' }))
  assert.equal(r.status, 502)
  fakeChat({ content: '' })
  r = await call('/api/text', 'POST', JSON.stringify({ text: 'hello' }))
  assert.equal(r.status, 502)
})
