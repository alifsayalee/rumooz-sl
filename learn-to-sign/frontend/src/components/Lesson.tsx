import { useMemo, useState } from 'react'
import type { Lesson as LessonT, Word } from '../types'
import { Close } from './icons'
import { LearnCard } from './LearnCard'
import { Recall } from './Recall'
import { SignPractice, type Practice } from './SignPractice'
import { StepDots } from './StepDots'
import { WatchSentence } from './WatchSentence'

type Step =
  | { kind: 'learn'; word: Word }
  | { kind: 'sign'; word: Word }
  | { kind: 'watch'; word: Word }
  | { kind: 'recall' }
  | { kind: 'done' }

/**
 * One lesson: for each new sign, watch it then sign it; then every sign again from memory, in a new order
 * (recall, not recognition of the video just seen); then any sentence to watch; then done. One task per
 * screen. Learners may skip a sign: the recogniser can be wrong, and a lesson should never get stuck on it.
 */
export function Lesson({ lesson, practice, onResult, onFinish, onExit }: {
  lesson: LessonT; practice: Practice
  onResult: (gloss: string, verdict: string) => void; onFinish: () => void; onExit: () => void
}) {
  const steps = useMemo<Step[]>(() => [
    ...lesson.words.flatMap(w => [{ kind: 'learn', word: w } as Step, { kind: 'sign', word: w } as Step]),
    { kind: 'recall' },
    ...lesson.watch.map(w => ({ kind: 'watch', word: w }) as Step),
    { kind: 'done' },
  ], [lesson])
  const [i, setI] = useState(0)
  const [recalled, setRecalled] = useState<[number, number] | null>(null)
  const step = steps[i]
  const next = () => setI(Math.min(i + 1, steps.length - 1))
  const mirrored = practice.mirrored

  return (
    <section className="lesson">
      <header className="lesson-head">
        <button className="close" onClick={onExit} aria-label="Back to all lessons"><Close /></button>
        <h1>{lesson.title}</h1>
        <StepDots at={i} total={steps.length} />
      </header>
      {step.kind === 'learn' && <LearnCard key={`l${i}`} word={step.word} mirrored={mirrored} onNext={next} />}
      {step.kind === 'sign' && (
        <SignPractice key={`s${i}`} word={step.word} practice={practice}
          onResult={v => onResult(step.word.gloss, v)} onNext={next} />
      )}
      {step.kind === 'recall' && (
        <Recall words={lesson.words} practice={practice} onResult={onResult} onDone={(r, n) => { setRecalled([r, n]); next() }} />
      )}
      {step.kind === 'watch' && <WatchSentence key={`w${i}`} sentence={step.word} mirrored={mirrored} onNext={next} />}
      {step.kind === 'done' && (
        <div className="panel">
          <p className="kicker">Lesson done</p>
          <h2>{lesson.title}</h2>
          {recalled && <p className="hint">You remembered {recalled[0]} of {recalled[1]} signs.</p>}
          <p className="hint">They will come back in Review: the hard ones sooner.</p>
          <button className="btn primary big" onClick={onFinish}>Back to lessons</button>
        </div>
      )}
    </section>
  )
}
