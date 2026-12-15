import { useMemo, useState } from 'react'
import type { Lesson as LessonT, Word } from '../types'
import { LearnCard } from './LearnCard'
import { Quiz } from './Quiz'
import { SignPractice } from './SignPractice'
import { WatchSentence } from './WatchSentence'

type Step =
  | { kind: 'learn'; word: Word }
  | { kind: 'sign'; word: Word }
  | { kind: 'watch'; word: Word }
  | { kind: 'quiz' }
  | { kind: 'done' }

/**
 * One lesson: for each new sign, watch it then sign it; then a short understanding quiz on all of them;
 * then any watch-only sentence; then done. Learners may skip a sign: the recogniser can be wrong, and a
 * lesson should never get stuck on it.
 */
export function Lesson({ lesson, pool, mirrored, onResult, onFinish, onExit }: {
  lesson: LessonT; pool: Word[]; mirrored: boolean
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

  return (
    <section className="lesson">
      <header className="lesson-head">
        <button className="link" onClick={onExit}>← All lessons</button>
        <h1>{lesson.title}</h1>
        <progress value={i} max={steps.length - 1} />
      </header>
      {step.kind === 'learn' && <LearnCard key={`l${i}`} word={step.word} mirrored={mirrored} onNext={next} />}
      {step.kind === 'sign' && (
        <SignPractice key={`s${i}`} word={step.word} mirrored={mirrored}
          onResult={v => onResult(step.word.gloss, v)} onNext={next} />
      )}
      {step.kind === 'quiz' && (
        <Quiz words={lesson.words} pool={pool} mirrored={mirrored} onDone={r => { setQuizRight(r); next() }} />
      )}
      {step.kind === 'watch' && <WatchSentence key={`w${i}`} sentence={step.word} mirrored={mirrored} onNext={next} />}
      {step.kind === 'done' && (
        <div className="done">
          <h2>Lesson done</h2>
          {quizRight !== null && <p>You understood {quizRight} of {lesson.words.length} signs in the quiz.</p>}
          <p>The signs you practised will come back in <b>Review</b>, sooner if they were hard.</p>
          <button className="primary big" onClick={onFinish}>Back to lessons</button>
        </div>
      )}
    </section>
  )
}
