// Static check: the player and document modules stay framework-free, so the mobile app can reuse them (NFR-13).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'

const src = path.resolve(import.meta.dirname, '../../src')
test('UT-80 src/player and src/document import no React (reusable outside the web page)', () => {
  for (const dir of ['player', 'document']) {
    for (const f of fs.readdirSync(path.join(src, dir)).filter((f) => f.endsWith('.ts'))) {
      const code = fs.readFileSync(path.join(src, dir, f), 'utf-8')
      assert.doesNotMatch(code, /from ['"]react(-dom)?['"]/, `${dir}/${f} imports React`)
    }
  }
})
