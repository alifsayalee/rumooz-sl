import assert from 'node:assert/strict'
import { test } from 'node:test'
import { due, record, GAP_DAYS } from './review.ts'

const DAY = 24 * 60 * 60 * 1000

test('UT-40 a first pass stays in box 1 and is due again today', () => {
  const d = record({}, 'mother', 'pass', 0)
  assert.equal(d.mother.box, 1)
  assert.deepEqual(due(d, 0), ['mother'])
})

test('UT-41 passes climb the boxes, a miss falls back to box 1', () => {
  let d = record({}, 'mother', 'pass', 0)
  d = record(d, 'mother', 'pass', 0)
  d = record(d, 'mother', 'pass', 0)
  assert.equal(d.mother.box, 3)
  assert.equal(d.mother.due, GAP_DAYS[3] * DAY)
  d = record(d, 'mother', 'try_again', 0)
  assert.equal(d.mother.box, 1)
})

test('UT-42 not sure and no sign change nothing', () => {
  const d = record({}, 'mother', 'pass', 0)
  assert.deepEqual(record(d, 'mother', 'not_sure', 5), d)
  assert.deepEqual(record(d, 'mother', 'no_sign', 5), d)
})

test('UT-43 a sign never really tried is not due', () => {
  assert.deepEqual(due(record({}, 'milk', 'not_sure', 0), 0), [])
})
