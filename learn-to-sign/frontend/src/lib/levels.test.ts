import { test } from 'node:test'
import assert from 'node:assert/strict'
import { current, isOpen, levels } from './levels.ts'

const lesson = (id: string) => ({ id, title: id, words: [], watch: [] })
const course = { status: '', units: [
  { id: 'u1', title: 'A', goal: '', lessons: [lesson('a1'), lesson('a2')] },
  { id: 'u2', title: 'B', goal: '', lessons: [lesson('b1')] },
] }

test('UT-45 levels are numbered across chapters and open one after another', () => {
  const all = levels(course)
  assert.deepEqual(all.map(l => [l.n, l.lesson.id, l.chapter]), [[1, 'a1', 0], [2, 'a2', 0], [3, 'b1', 1]])
  assert.deepEqual(all.map((_, i) => isOpen(all, i, [])), [true, false, false])
  assert.deepEqual(all.map((_, i) => isOpen(all, i, ['a1'])), [true, true, false])
  assert.equal(current(all, ['a1'])?.lesson.id, 'a2')
  assert.equal(current(all, ['a1', 'a2', 'b1'])?.lesson.id, 'b1')
})
