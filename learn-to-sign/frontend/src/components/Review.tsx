import { useState } from 'react'
import type { Word } from '../types'
import { Close } from './icons'
import { SignPractice, type Practice } from './SignPractice'
import { StepDots } from './StepDots'

/** Signs that are due again (lib/review.ts), signed from memory first: the teacher video is shown beside. */
export function Review({ words, practice, onResult, onExit }: {
  words: Word[]; practice: Practice; onResult: (gloss: string, verdict: string) => void; onExit: () => void
}) {
  const [i, setI] = useState(0)
  if (!words.length || i >= words.length) {
    return (
      <section className="lesson">
        <div className="panel">
          <p className="kicker">Review</p>
          <h2>{words.length ? 'Review done' : 'Nothing to review right now'}</h2>
          <button className="btn primary big" onClick={onExit}>Back to lessons</button>
        </div>
      </section>
    )
  }
  return (
    <section className="lesson">
      <header className="lesson-head">
        <button className="close" onClick={onExit} aria-label="Back to all lessons"><Close /></button>
        <h1>Review</h1>
        <StepDots at={i} total={words.length} />
      </header>
      <SignPractice key={words[i].gloss} word={words[i]} practice={practice} review
        onResult={v => onResult(words[i].gloss, v)} onNext={() => setI(i + 1)} />
    </section>
  )
}
