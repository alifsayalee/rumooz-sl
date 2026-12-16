import { useState } from 'react'
import type { Word } from '../types'
import { UI } from '../lib/pictures'
import { LessonShell } from './LessonShell'
import { Peep } from './Peep'
import { Pic } from './Pic'
import { SignPractice, type Practice } from './SignPractice'

/** Signs that are due again (lib/review.ts), signed from memory: the teacher is shown after the try. */
export function Review({ words, practice, onResult, onExit }: {
  words: Word[]; practice: Practice; onResult: (gloss: string, verdict: string) => void; onExit: () => void
}) {
  const [i, setI] = useState(0)
  if (!words.length || i >= words.length) {
    return (
      <section className="complete">
        <div className="complete-art"><Peep name="teacher" color="#ddf4ff" size={200} /><Pic code={UI.muscle} size={76} className="complete-party" /></div>
        <h1>{words.length ? 'Review done!' : 'Nothing to review right now'}</h1>
        <p className="complete-sub">{words.length ? `${words.length} signs practised. They come back when they need to.` : 'Finish a lesson first; its signs come back here.'}</p>
        <div className="complete-actions"><button className="btn green big" onClick={onExit}>Continue</button></div>
      </section>
    )
  }
  return (
    <LessonShell at={i} total={words.length} onExit={onExit}>
      <SignPractice key={words[i].gloss} word={words[i]} practice={practice} fromMemory
        onResult={v => onResult(words[i].gloss, v)} onNext={() => setI(i + 1)} />
    </LessonShell>
  )
}
