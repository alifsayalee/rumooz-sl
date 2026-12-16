import { useEffect, useMemo, useRef, useState } from 'react'
import type { Word } from '../types'
import { SignPractice, type Practice } from './SignPractice'

function shuffle<T>(xs: T[]): T[] {
  const a = [...xs]
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[a[i], a[j]] = [a[j], a[i]]
  }
  return a
}

/**
 * End of the lesson: each sign once more, from memory, in a new order. The learner sees only the word.
 * Only the signs the camera checks: each gets its verdict (the teacher is shown after the try).
 */
export function Recall({ words, practice, onResult, onDone }: {
  words: Word[]; practice: Practice; onResult: (gloss: string, verdict: string) => void
  onDone: (right: number, total: number) => void
}) {
  const order = useMemo(() => shuffle(words.filter(w => w.graded)), [words])
  const [i, setI] = useState(0)
  const right = useRef(0)
  const last = useRef('')
  const w = order[i]
  const next = () => {
    if (last.current === 'pass') right.current += 1
    last.current = ''
    if (i + 1 < order.length) setI(i + 1)
    else onDone(right.current, order.length)
  }
  const result = (v: string) => { last.current = v; onResult(w.gloss, v) }
  const skipped = useRef(false)
  useEffect(() => {                                  // no sign in this level that the camera checks: nothing to recall
    if (!order.length && !skipped.current) { skipped.current = true; onDone(0, 0) }
  }, [order, onDone])
  if (!w) return null
  return <SignPractice key={w.gloss} word={w} practice={practice} fromMemory onResult={result} onNext={next} />
}
