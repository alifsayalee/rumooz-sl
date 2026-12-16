import { test } from 'node:test'
import assert from 'node:assert/strict'
import { advise, type P } from './coach.ts'

/** A learner placed well: nose high in the middle, shoulders wide, elbows and wrists low, all inside. */
function person(over: Partial<Record<number, P>> = {}): P[] {
  const p: P[] = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5 }))
  Object.assign(p, { 0: { x: 0.5, y: 0.3 }, 11: { x: 0.65, y: 0.5 }, 12: { x: 0.35, y: 0.5 },
    13: { x: 0.7, y: 0.75 }, 14: { x: 0.3, y: 0.75 }, 15: { x: 0.68, y: 0.92 }, 16: { x: 0.32, y: 0.92 } }, over)
  return p
}

test('UT-38 a learner placed like the training videos is told to record', () => {
  assert.equal(advise(person()), 'good')
})
test('UT-39 sitting too close: elbows below the picture', () => {
  assert.equal(advise(person({ 13: { x: 0.75, y: 1.1 }, 14: { x: 0.25, y: 1.05 } })), 'show_elbows')
  assert.equal(advise(person({ 11: { x: 0.8, y: 0.99 } })), 'show_shoulders')
})
test('UT-44 too far, off to the side, hands up, nobody', () => {
  assert.equal(advise(person({ 11: { x: 0.56, y: 0.5 }, 12: { x: 0.46, y: 0.5 } })), 'come_closer')
  assert.equal(advise(person({ 0: { x: 0.85, y: 0.3 } })), 'center')
  assert.equal(advise(person({ 15: { x: 0.6, y: 0.4 } })), 'hands_down')
  assert.equal(advise(undefined), 'no_person')
})
