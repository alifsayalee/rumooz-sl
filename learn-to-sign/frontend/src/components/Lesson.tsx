import { useEffect, useMemo, useRef, useState } from 'react'
import confetti from 'canvas-confetti'
import type { Lesson as LessonT, Word } from '../types'
import { UI } from '../lib/pictures'
import { LessonShell } from './LessonShell'
import { Peep } from './Peep'
import { Pic } from './Pic'
import { Recall } from './Recall'
import { SignPractice, type Practice } from './SignPractice'
import { WatchSentence } from './WatchSentence'

type Step =
  | { kind: 'sign'; word: Word }
  | { kind: 'watch'; word: Word }
  | { kind: 'recall' }
  | { kind: 'done' }

/**
 * One lesson: for each new sign, one screen with the teacher beside the camera (watch, then sign); then every
 * sign again from memory, in a new order (recall, not recognition of the video just seen); then any sentence to
 * watch; then the lesson-complete screen. Learners may skip a sign: the recogniser can be wrong, and a lesson
 * should never get stuck on it.
 */
export function Lesson({ lesson, practice, onResult, onFinish, onExit }: {
  lesson: LessonT; practice: Practice
  onResult: (gloss: string, verdict: string) => void; onFinish: () => void; onExit: () => void
}) {
  const steps = useMemo<Step[]>(() => [
    ...lesson.words.map(w => ({ kind: 'sign', word: w }) as Step),
    { kind: 'recall' },
    ...lesson.watch.map(w => ({ kind: 'watch', word: w }) as Step),
    { kind: 'done' },
  ], [lesson])
  const [i, setI] = useState(0)
  const [recalled, setRecalled] = useState<[number, number] | null>(null)
  const started = useRef(Date.now())
  const step = steps[i]
  const next = () => setI(Math.min(i + 1, steps.length - 1))

  if (step.kind === 'done') {
    return <Complete title={lesson.title} signs={lesson.words.length} recalled={recalled}
      seconds={Math.round((Date.now() - started.current) / 1000)} onFinish={onFinish} />
  }
  return (
    <LessonShell at={i} total={steps.length - 1} onExit={onExit}>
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

/** Lesson complete: confetti, a cheering person and three tiles, as language apps end a lesson. */
function Complete({ title, signs, recalled, seconds, onFinish }: {
  title: string; signs: number; recalled: [number, number] | null; seconds: number; onFinish: () => void
}) {
  useEffect(() => {
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return
    const end = Date.now() + 1200
    const shoot = () => {
      confetti({ particleCount: 40, spread: 70, origin: { x: 0.2, y: 0.7 }, colors: ['#58cc02', '#ffc800', '#1cb0f6', '#ff4b4b', '#ce82ff'] })
      confetti({ particleCount: 40, spread: 70, origin: { x: 0.8, y: 0.7 }, colors: ['#58cc02', '#ffc800', '#1cb0f6', '#ff4b4b', '#ce82ff'] })
      if (Date.now() < end) setTimeout(shoot, 300)
    }
    shoot()
  }, [])
  const time = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`
  return (
    <section className="complete">
      <div className="complete-art">
        <Peep name="cheer" color="#ffe9a3" size={220} />
        <Pic code={UI.party} size={84} className="complete-party" />
      </div>
      <h1>Lesson complete!</h1>
      <p className="complete-sub">{title}</p>
      <div className="tiles">
        <div className="tile green"><span>Signs</span><b><Pic code={UI.books} size={30} />{signs}</b></div>
        <div className="tile gold"><span>Remembered</span><b><Pic code={UI.target} size={30} />{recalled ? `${recalled[0]}/${recalled[1]}` : '–'}</b></div>
        <div className="tile blue"><span>Time</span><b><Pic code={UI.fire} size={30} />{time}</b></div>
      </div>
      <p className="complete-note">These signs come back in Review: the hard ones sooner.</p>
      <div className="complete-actions"><button className="btn green big" onClick={onFinish}>Continue</button></div>
    </section>
  )
}
