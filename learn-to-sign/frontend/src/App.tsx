import { useEffect, useMemo, useState } from 'react'
import { getCourse, getStatus, testSession } from './api'
import { Lesson } from './components/Lesson'
import { Levels } from './components/Levels'
import { Review } from './components/Review'
import { ServerDown } from './components/StatusBar'
import { Welcome } from './components/Welcome'
import { current, levels } from './lib/levels'
import { due, record } from './lib/review'
import { load, save, type Progress } from './lib/store'
import { AvatarReady } from './lib/teacherPrefs'
import type { Course, Status, Word } from './types'

type Screen =
  | { kind: 'welcome' } | { kind: 'levels' }
  | { kind: 'level'; id: string } | { kind: 'review'; words: Word[] }

/** Settings kept in this browser: mirror view, and whether the mirror card was seen. */
function useFlag(key: string, on: string, initial: boolean) {
  const [v, setV] = useState(() => { const s = localStorage.getItem(key); return s === null ? initial : s === on })
  useEffect(() => localStorage.setItem(key, v ? on : 'off'), [key, on, v])
  return [v, setV] as const
}

/**
 * Pages, one task each: Welcome (one button), Levels (one chapter at a time), a Level (one sign at a time),
 * Level complete (next level). Look: the Claude Doc "Learn-to-sign: design plan".
 */
export function App() {
  const [course, setCourse] = useState<Course | null>(null)
  const [status, setStatus] = useState<Status | null | undefined>(undefined)   // undefined: not asked yet
  const [error, setError] = useState('')
  const [screen, setScreen] = useState<Screen>({ kind: 'welcome' })
  const [progress, setProgress] = useState<Progress>(load)
  const [mirrored, setMirrored] = useFlag('rumooz-mirror', 'on', true)
  const [mirrorSeen, setMirrorSeen] = useFlag('rumooz-mirror-card', 'seen', false)

  const loadCourse = () => { setError(''); getCourse().then(setCourse).catch(e => setError(String(e))) }
  useEffect(loadCourse, [])
  useEffect(() => {                                   // the word model may still be starting: ask again
    const ask = () => getStatus().then(setStatus).catch(() => setStatus(null))
    ask()
    const t = setInterval(ask, 5000)
    return () => clearInterval(t)
  }, [])
  useEffect(() => save(progress), [progress])
  useEffect(() => { window.scrollTo(0, 0) }, [screen])   // braces: scrollTo may return a promise

  const all = useMemo(() => (course ? levels(course) : []), [course])
  const words = useMemo(() => {
    const m = new Map<string, Word>()
    all.forEach(l => l.lesson.words.forEach(w => m.set(w.gloss, w)))
    return m
  }, [all])
  const dueWords = due(progress.deck, Date.now()).map(g => words.get(g)).filter((w): w is Word => !!w)
  const next = current(all, progress.lessonsDone)

  const onResult = (gloss: string, verdict: string) =>
    setProgress(p => ({ ...p, deck: record(p.deck, gloss, verdict, Date.now()) }))
  const practice = { mirrored, setMirrored, mirrorSeen, onMirrorSeen: () => setMirrorSeen(true), status }
  const level = screen.kind === 'level' ? all.find(l => l.lesson.id === screen.id) : undefined
  const after = level ? all[level.n] : undefined          // the level after this one, if any
  const inside = screen.kind === 'level' || screen.kind === 'review'

  return (
    <AvatarReady.Provider value={!!status?.avatar}>
      <div className="app">
        {testSession() && (
          <div className="test-banner">
            Test recording: every try is saved as <b>{testSession() === 'sign' ? 'a real sign of the word shown' : 'NOT a sign (resting, scratching, waving…)'}</b>.
          </div>
        )}
        {!inside && (
          <header className="top">
            <button className="wordmark" onClick={() => setScreen({ kind: 'welcome' })}>Rumooz</button>
            {screen.kind === 'levels' && <span className="top-note">Learn to sign</span>}
          </header>
        )}
        {(error || status === null) && !course && <ServerDown onRetry={loadCourse} />}
        {course && screen.kind === 'welcome' && (
          <Welcome next={next} started={progress.lessonsDone.length > 0} dueCount={dueWords.length}
            onPlay={() => next && setScreen({ kind: 'level', id: next.lesson.id })}
            onLevels={() => setScreen({ kind: 'levels' })}
            onReview={() => setScreen({ kind: 'review', words: dueWords })} />
        )}
        {course && screen.kind === 'levels' && (
          <Levels course={course} done={progress.lessonsDone} onLevel={id => setScreen({ kind: 'level', id })} />
        )}
        {course && level && (
          <Lesson key={level.lesson.id} level={level} after={after} practice={practice} onResult={onResult}
            onExit={() => setScreen({ kind: 'levels' })}
            onDone={() => setProgress(p => ({ ...p, lessonsDone: [...new Set([...p.lessonsDone, level.lesson.id])] }))}
            onNextLevel={() => setScreen(after ? { kind: 'level', id: after.lesson.id } : { kind: 'levels' })}
            onLevels={() => setScreen({ kind: 'levels' })} />
        )}
        {course && screen.kind === 'review' && (
          <Review words={screen.words} practice={practice} onResult={onResult} onExit={() => setScreen({ kind: 'welcome' })} />
        )}
      </div>
    </AvatarReady.Provider>
  )
}
