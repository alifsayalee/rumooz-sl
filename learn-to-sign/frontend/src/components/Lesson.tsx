import { useEffect, useMemo, useState } from 'react'
import type { Word } from '../types'
import type { Level } from '../lib/levels'
import { LessonShell } from './LessonShell'
import { Band } from './Peep'
import { Recall } from './Recall'
import { SignPractice, type Practice } from './SignPractice'
import { WatchSentence } from './WatchSentence'

type Step =
  | { kind: 'sign'; word: Word }
  | { kind: 'watch'; word: Word }
  | { kind: 'recall' }
  | { kind: 'done' }

/**
 * One level: for each new sign, one screen with the teacher beside the camera (watch, then sign); then every
 * sign again from memory, in a new order (recall, not recognition of the video just seen); then any sentence to
 * watch; then the level is done and the next one opens. Learners may skip a sign: the recogniser can be wrong,
 * and a level should never get stuck on it.
 */
export function Lesson({ level, after, practice, onResult, onExit, onDone, onNextLevel, onLevels }: {
  level: Level; after?: Level; practice: Practice
  onResult: (gloss: string, verdict: string) => void; onExit: () => void
  onDone: () => void; onNextLevel: () => void; onLevels: () => void
}) {
  const lesson = level.lesson
  const steps = useMemo<Step[]>(() => [
    ...lesson.words.map(w => ({ kind: 'sign', word: w }) as Step),
    { kind: 'recall' },
    ...lesson.watch.map(w => ({ kind: 'watch', word: w }) as Step),
    { kind: 'done' },
  ], [lesson])
  const [i, setI] = useState(0)
  const [recalled, setRecalled] = useState<[number, number] | null>(null)
  const step = steps[i]
  const next = () => setI(Math.min(i + 1, steps.length - 1))
  useEffect(() => { if (step.kind === 'done') onDone() }, [step.kind])   // eslint-disable-line react-hooks/exhaustive-deps

  if (step.kind === 'done') {
    return (
      <section className="finish">
        <Band height={170} />
        <p className="eyebrow">Level {level.n} done</p>
        <h1>{lesson.title}</h1>
        <p className="lead">
          {lesson.words.length} signs{recalled && recalled[1] ? `, ${recalled[0]} of ${recalled[1]} from memory` : ''}.
          {after ? ` Level ${after.n} is open.` : ' That was the last level.'}
        </p>
        <button className="pill big" onClick={after ? onNextLevel : onLevels}>{after ? `Play level ${after.n}` : 'All levels'}</button>
        {after && <button className="text-btn" onClick={onLevels}>All levels</button>}
      </section>
    )
  }
  return (
    <LessonShell at={i} total={steps.length - 1} label={`Level ${level.n} · ${lesson.title}`} practice={practice} onExit={onExit}>
      {step.kind === 'sign' && (
        <SignPractice key={`s${i}`} word={step.word} practice={practice}
          onResult={v => onResult(step.word.gloss, v)} onNext={next} />
      )}
      {step.kind === 'recall' && (
        <Recall words={lesson.words} practice={practice} onResult={onResult} onDone={(r, n) => { setRecalled([r, n]); next() }} />
      )}
      {step.kind === 'watch' && <WatchSentence key={`w${i}`} sentence={step.word} mirrored={practice.mirrored} onNext={next} />}
    </LessonShell>
  )
}
