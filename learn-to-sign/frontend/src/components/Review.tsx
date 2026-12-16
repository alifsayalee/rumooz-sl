import { useState } from 'react'
import type { Word } from '../types'
import { LessonShell } from './LessonShell'
import { Band } from './Peep'
import { SignPractice, type Practice } from './SignPractice'

/** Signs that are due again (lib/review.ts), signed from memory: the teacher is shown after the try. */
export function Review({ words, practice, onResult, onExit }: {
  words: Word[]; practice: Practice; onResult: (gloss: string, verdict: string) => void; onExit: () => void
}) {
  const [i, setI] = useState(0)
  if (!words.length || i >= words.length) {
    return (
      <section className="finish">
        <Band height={170} />
        <p className="eyebrow">Practice</p>
        <h1>{words.length ? 'All done' : 'Nothing to practise'}</h1>
        <p className="lead">{words.length ? 'These signs come back when they need to.' : 'Finish a level first; its signs come back here.'}</p>
        <button className="pill big" onClick={onExit}>Back</button>
      </section>
    )
  }
  return (
    <LessonShell at={i} total={words.length} label="Practice" practice={practice} onExit={onExit}>
      <SignPractice key={words[i].gloss} word={words[i]} practice={practice} fromMemory
        onResult={v => onResult(words[i].gloss, v)} onNext={() => setI(i + 1)} />
    </LessonShell>
  )
}
