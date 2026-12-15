import assert from 'node:assert/strict'
import { test } from 'node:test'
import { BONES, frameAt } from './skeleton.ts'

test('UT-50 frameAt picks the frame shown at a time', () => {
  const t = [0, 40, 80, 120]
  assert.equal(frameAt(t, 0), 0)
  assert.equal(frameAt(t, 79), 1)
  assert.equal(frameAt(t, 80), 2)
  assert.equal(frameAt(t, 5000), 3)
  assert.equal(frameAt([], 10), -1)
})

test('UT-51 bones stay inside the 75-point layout', () => {
  for (const [a, b] of BONES) assert.ok(a >= 0 && b < 75 && a !== b)
})
