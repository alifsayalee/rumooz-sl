// Unit tests: typed text -> English in the browser (src/user/typedText.ts), with the server route faked.
// Requirement FR-17: Groq's English is used when it answers; otherwise the typed text is signed as it is.
import { test, beforeEach } from 'node:test'
import assert from 'node:assert/strict'
import { typedToEnglish, clearTypedCache } from '../../src/user/typedText.ts'

let calls = 0
const reply = (status: number, body: unknown) => (async () => { calls++; return new Response(JSON.stringify(body), { status }) }) as unknown as typeof fetch
beforeEach(() => { calls = 0; clearTypedCache() })

const eng = async (...a: Parameters<typeof typedToEnglish>) => (await typedToEnglish(...a)).english

test('UT-84 Groq English is used, and the same text is not sent twice', async () => {
  const f = reply(200, { english: 'Where is the bathroom?' })
  assert.deepEqual(await typedToEnglish('bathroom kahan hai', f), { english: 'Where is the bathroom?', why: '' })
  assert.equal(await eng('  bathroom kahan hai ', f), 'Where is the bathroom?')
  assert.equal(calls, 1)
})

test('UT-85 any Groq failure gives null and a reason, so the typed text is signed as it is (no key, old server, busy, down, empty, slow)', async () => {
  const noKey = await typedToEnglish('hello', reply(401, { error: 'No Groq API key yet', needKey: true }))
  assert.equal(noKey.english, null); assert.match(noKey.why, /no Groq key/)
  assert.equal(await eng('hi there', reply(200, { english: 'Hi there.' })), null)   // no key: Groq skipped for a minute
  assert.equal(calls, 1)
  clearTypedCache()
  assert.equal(await eng('hello', reply(429, { error: 'busy' })), null)
  const old = await typedToEnglish('hello', reply(404, ''))      // dev server still running the old code
  assert.equal(old.english, null); assert.match(old.why, /restart the app/)
  assert.equal(await eng('hello', reply(502, { error: 'down' })), null)
  assert.equal(await eng('hello', reply(200, { english: '  ' })), null)
  const throws = (async () => { throw new TypeError('Failed to fetch') }) as unknown as typeof fetch
  assert.equal(await eng('hello', throws), null)
  const hangs = ((_u: string, init: RequestInit) => new Promise((_r, reject) =>
    init.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError'))))) as unknown as typeof fetch
  const t0 = Date.now()
  const slow = await typedToEnglish('hello', hangs, 200)
  assert.equal(slow.english, null); assert.match(slow.why, /did not answer/)
  assert.ok(Date.now() - t0 < 1000)
  assert.equal(await eng('   ', reply(200, { english: 'x' })), null)   // nothing typed: nothing sent
  // failures are not cached: once Groq answers, its English is used
  assert.equal(await eng('hello', reply(200, { english: 'Hello.' })), 'Hello.')
})
