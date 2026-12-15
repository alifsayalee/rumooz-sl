import { useMemo, useState } from 'react'
import type { Lesson as LessonT, Word } from '../types'
import { Close } from './icons'
import { LearnCard } from './LearnCard'
import { Quiz } from './Quiz'
import { SignPractice, type Practice } from './SignPractice'
import { StepDots } from './StepDots'
import { WatchSentence } from './WatchSentence'

type Step =
  | { kind: 'learn'; word: Word }
  | { kind: 'sign'; word: Word }
  | { kind: 'watch'; word: Word }
  | { kind: 'quiz' }
  | { kind: 'done' }

/**
 * One lesson: for each new sign, watch it then sign it; then a short understanding quiz on all of them;
 * then any watch-only sentence; then done. One task per screen. Learners may skip a sign: the recogniser
 * can be wrong, and a lesson should never get stuck on it.
 */
export function Lesson({ lesson, pool, practice, onResult, onFinish, onExit }: {
  lesson: LessonT; pool: Word[]; practice: Practice
  onResult: (gloss: string, verdict: string) => void; onFinish: () => void; onExit: () => void
}) {
  const steps = useMemo<Step[]>(() => [
    ...lesson.words.flatMap(w => [{ kind: 'learn', word: w } as Step, { kind: 'sign', word: w } as Step]),
    { kind: 'quiz' },
    ...lesson.watch.map(w => ({ kind: 'watch', word: w }) as Step),
    { kind: 'done' },
  ], [lesson])
  const [i, setI] = useState(0)
  const [quizRight, setQuizRight] = useState<number | null>(null)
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
      {step.kind === 'quiz' && (
        <Quiz words={lesson.words} pool={pool} mirrored={mirrored} onDone={r => { setQuizRight(r); next() }} />
      )}
      {step.kind === 'watch' && <WatchSentence key={`w${i}`} sentence={step.word} mirrored={mirrored} onNext={next} />}
      {step.kind === 'done' && (
        <div className="panel">
          <p className="kicker">Lesson done</p>
          <h2>{lesson.title}</h2>
          {quizRight !== null && <p className="hint">You understood {quizRight} of {lesson.words.length} signs in the quiz.</p>}
          <p className="hint">The signs you practised will come back in Review, sooner if they were hard.</p>
          <button className="btn primary big" onClick={onFinish}>Back to lessons</button>
        </div>
      )}
    </section>
  )
}
