import { useState } from 'react'
import type { Word } from '../types'
import { SignPractice } from './SignPractice'

/** Signs that are due again (lib/review.ts), signed from memory first: the teacher video is shown beside. */
export function Review({ words, mirrored, onResult, onExit }: {
  words: Word[]; mirrored: boolean; onResult: (gloss: string, verdict: string) => void; onExit: () => void
}) {
  const [i, setI] = useState(0)
  if (!words.length || i >= words.length) {
    return (
      <section className="lesson">
        <div className="done">
          <h2>{words.length ? 'Review done' : 'Nothing to review right now'}</h2>
          <button className="primary big" onClick={onExit}>Back to lessons</button>
        </div>
      </section>
    )
  }
  return (
    <section className="lesson">
      <header className="lesson-head">
        <button className="link" onClick={onExit}>← All lessons</button>
        <h1>Review</h1>
        <progress value={i} max={words.length} />
      </header>
      <SignPractice key={words[i].gloss} word={words[i]} mirrored={mirrored}
        onResult={v => onResult(words[i].gloss, v)} onNext={() => setI(i + 1)} />
    </section>
  )
}
