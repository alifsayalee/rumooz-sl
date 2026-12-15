/** One step of a lesson: a miss is due for review, a pass is remembered. */
import { due, record } from '../../../frontend/src/lib/review.ts'

const gloss = process.argv[2]
if (!gloss) {
  console.error('need a gloss')
  process.exit(1)
}
const missed = record({}, gloss, 'try_again', 0)
if (!due(missed, 0).includes(gloss)) {
  console.error('a miss was not due')
  process.exit(2)
}
const passed = record({}, gloss, 'pass', 0)
if (passed[gloss].tries !== 1 || passed[gloss].passes !== 1) {
  console.error('a pass was not remembered')
  process.exit(3)
}
console.log('ok')
