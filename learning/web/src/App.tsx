import { useEffect, useMemo, useState } from 'react'
import { getCourse, getStatus, testSession } from './api'
import { CourseMap } from './components/CourseMap'
import { Lesson } from './components/Lesson'
import { Review } from './components/Review'
import { StatusBar } from './components/StatusBar'
import { due, record } from './lib/review'
import { load, save, type Progress } from './lib/store'
import type { Course, Status, Word } from './types'

type Screen = { kind: 'course' } | { kind: 'lesson'; id: string } | { kind: 'review'; words: Word[] }

export function App() {
  const [course, setCourse] = useState<Course | null>(null)
  const [status, setStatus] = useState<Status | null>(null)
  const [error, setError] = useState('')
  const [screen, setScreen] = useState<Screen>({ kind: 'course' })
  const [progress, setProgress] = useState<Progress>(load)
  const [mirrored, setMirrored] = useState(() => localStorage.getItem('rumooz-mirror') !== 'off')

  useEffect(() => { getCourse().then(setCourse).catch(e => setError(String(e))) }, [])
  useEffect(() => {                                   // the word model may still be starting: ask again
    const ask = () => getStatus().then(setStatus).catch(() => setStatus(null))
    ask()
    const t = setInterval(ask, 5000)
    return () => clearInterval(t)
  }, [])
  useEffect(() => save(progress), [progress])
  useEffect(() => localStorage.setItem('rumooz-mirror', mirrored ? 'on' : 'off'), [mirrored])

  const words = useMemo(() => {
    const m = new Map<string, Word>()
    course?.units.forEach(u => u.lessons.forEach(l => l.words.forEach(w => m.set(w.gloss, w))))
    return m
  }, [course])
  const pool = useMemo(() => [...words.values()], [words])   // stable: the quiz must not reshuffle on re-render
  const dueWords = due(progress.deck, Date.now()).map(g => words.get(g)).filter((w): w is Word => !!w)

  const onResult = (gloss: string, verdict: string) =>
    setProgress(p => ({ ...p, deck: record(p.deck, gloss, verdict, Date.now()) }))
  const lesson = screen.kind === 'lesson' ? course?.units.flatMap(u => u.lessons).find(l => l.id === screen.id) : undefined

  return (
    <div className="app">
      <header className="top">
        <div className="brand">Rumooz <span>learn Pakistan Sign Language</span></div>
        <label className="mirror">
          <input type="checkbox" checked={mirrored} onChange={e => setMirrored(e.target.checked)} />
          Mirror view
        </label>
      </header>
      <p className="mirror-rule">
        {mirrored
          ? 'Mirror view is on: the teacher and your camera are shown like a mirror. Move the hand that is on the same side of the screen as the teacher’s.'
          : 'Mirror view is off: the teacher is shown as you would see them face to face. Their right hand is on your left.'}
      </p>
      <StatusBar status={status} />
      {testSession() && (
        <div className="status test">
          Test recording session: every try is saved as <b>{testSession() === 'sign' ? 'a real sign of the word shown' : 'NOT a sign (resting, scratching, waving…)'}</b>.
        </div>
      )}
      {error && <p className="warn">Could not load the lessons: {error}</p>}
      {course && screen.kind === 'course' && (
        <CourseMap course={course} done={progress.lessonsDone} dueCount={dueWords.length}
          onLesson={id => setScreen({ kind: 'lesson', id })} onReview={() => setScreen({ kind: 'review', words: dueWords })} />
      )}
      {course && lesson && (
        <Lesson lesson={lesson} pool={pool} mirrored={mirrored} onResult={onResult}
          onExit={() => setScreen({ kind: 'course' })}
          onFinish={() => {
            setProgress(p => ({ ...p, lessonsDone: [...new Set([...p.lessonsDone, lesson.id])] }))
            setScreen({ kind: 'course' })
          }} />
      )}
      {course && screen.kind === 'review' && (
        <Review words={screen.words} mirrored={mirrored} onResult={onResult} onExit={() => setScreen({ kind: 'course' })} />
      )}
      <footer className="credit">
        Sign videos: Hamza Foundation Academy for the Deaf, Lahore (HFAD), CC BY 4.0, via sign-language-translator/sign-language-datasets.
      </footer>
    </div>
  )
}
