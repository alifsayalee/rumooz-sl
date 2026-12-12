// Unit tests: fetching clips (src/player/clipLoader.ts). Requirements FR-13 (avatar clip folders), NFR-10.
import { test, beforeEach } from 'node:test'
import assert from 'node:assert/strict'
import { ClipLoader } from '../../src/player/clipLoader.ts'

type Files = Record<string, unknown>
let calls: string[] = []
/** fake server: JSON for known URLs; anything else answered like Vite does (index.html, status 200) */
function serve(files: Files) {
  calls = []
  globalThis.fetch = (async (url: string) => {
    calls.push(url)
    if (url in files) return new Response(JSON.stringify(files[url]), { status: 200, headers: { 'content-type': 'application/json' } })
    return new Response('<!doctype html>', { status: 200, headers: { 'content-type': 'text/html' } })
  }) as typeof fetch
}
beforeEach(() => { calls = [] })

test('UT-40 the clip index is loaded', async () => {
  serve({ '/clips/clips_index.json': { go: [] } })
  assert.deepEqual(await new ClipLoader('/clips').index(), { go: [] })
})

test('UT-41 missing index gives a clear message (not a crash on HTML)', async () => {
  serve({})
  await assert.rejects(new ClipLoader('/clips').index(), /clips_index\.json not found.*run the backend pipeline/)
})

test('UT-42 avatar folder not built -> falls back to the default clips', async () => {
  serve({ '/clips_v4/clips_index.json': { go: [] }, '/clips_v4/x/go.json': { id: 'jensen-go' } })
  const l = new ClipLoader('/clips_v4_miko', '/clips_v4')
  assert.deepEqual(await l.index(), { go: [] })
  assert.equal(l.usingFallback, true)
  assert.deepEqual(await l.clip('x/go.json'), { id: 'jensen-go' })
})

test('UT-43 one clip missing for this avatar -> that clip comes from the fallback folder', async () => {
  serve({ '/clips_v4_miko/clips_index.json': {}, '/clips_v4/x/go.json': { id: 'jensen-go' } })
  const l = new ClipLoader('/clips_v4_miko', '/clips_v4')
  await l.index()
  assert.deepEqual(await l.clip('x/go.json'), { id: 'jensen-go' })
})

test('UT-44 a clip is downloaded once and then cached', async () => {
  serve({ '/clips/a.json': { id: 'a' } })
  const l = new ClipLoader('/clips')
  await l.clip('a.json'); await l.clip('a.json'); await l.clip('a.json')
  assert.equal(calls.length, 1)
})

test('UT-45 a failed download is not cached, so it can be retried', async () => {
  serve({})
  const l = new ClipLoader('/clips')
  await assert.rejects(l.clip('a.json'), /clip a\.json/)
  serve({ '/clips/a.json': { id: 'a' } })
  await new Promise((r) => setTimeout(r, 0))
  assert.deepEqual(await l.clip('a.json'), { id: 'a' })
})
