import { useEffect, useMemo, useState } from 'react'
import { getCourse, getStatus, testSession } from './api'
import { Home } from './components/Home'
import { Lesson } from './components/Lesson'
import { Review } from './components/Review'
import { ServerDown } from './components/StatusBar'
import { Hand } from './components/icons'
import { due, record } from './lib/review'
import { AvatarReady } from './lib/teacherPrefs'
import { load, save, type Progress } from './lib/store'
import type { Course, Status, Word } from './types'

type Screen = { kind: 'course' } | { kind: 'lesson'; id: string } | { kind: 'review'; words: Word[] }

/** Settings kept in this browser: mirror view, and whether the mirror card was seen. */
function useFlag(key: string, on: string, initial: boolean) {
  const [v, setV] = useState(() => { const s = localStorage.getItem(key); return s === null ? initial : s === on })
  useEffect(() => localStorage.setItem(key, v ? on : 'off'), [key, on, v])
  return [v, setV] as const
}

export function App() {
  const [course, setCourse] = useState<Course | null>(null)
  const [status, setStatus] = useState<Status | null | undefined>(undefined)   // undefined: not asked yet
  const [error, setError] = useState('')
  const [screen, setScreen] = useState<Screen>({ kind: 'course' })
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

  const words = useMemo(() => {
    const m = new Map<string, Word>()
    course?.units.forEach(u => u.lessons.forEach(l => l.words.forEach(w => m.set(w.gloss, w))))
    return m
  }, [course])
  const dueWords = due(progress.deck, Date.now()).map(g => words.get(g)).filter((w): w is Word => !!w)

  const onResult = (gloss: string, verdict: string) =>
    setProgress(p => ({ ...p, deck: record(p.deck, gloss, verdict, Date.now()) }))
  const lesson = screen.kind === 'lesson' ? course?.units.flatMap(u => u.lessons).find(l => l.id === screen.id) : undefined
  const practice = { mirrored, setMirrored, mirrorSeen, onMirrorSeen: () => setMirrorSeen(true), status }
  const home = () => setScreen({ kind: 'course' })

  return (
    <AvatarReady.Provider value={!!status?.avatar}>
    <div className="app">
      <header className="top">
        <button className="brand" onClick={home} aria-label="Rumooz home">
          <span className="logo"><Hand /></span>
          <span className="brand-name">Rumooz</span>
          <span className="brand-sub">Learn to sign</span>
        </button>
        <span className="spacer" />
        <label className="switch" title="Show the teacher and your camera like a mirror">
          <input type="checkbox" checked={mirrored} onChange={e => setMirrored(e.target.checked)} />
          <span>Mirror</span>
        </label>
      </header>
      {testSession() && (
        <div className="test-banner">
          Test recording session: every try is saved as <b>{testSession() === 'sign' ? 'a real sign of the word shown' : 'NOT a sign (resting, scratching, waving…)'}</b>.
        </div>
      )}
      <main className="main">
        {(error || status === null) && !course && <ServerDown onRetry={loadCourse} />}
        {course && screen.kind === 'course' && (
          <Home course={course} done={progress.lessonsDone} dueCount={dueWords.length}
            onLesson={id => setScreen({ kind: 'lesson', id })} onReview={() => setScreen({ kind: 'review', words: dueWords })} />
        )}
        {course && lesson && (
          <Lesson lesson={lesson} practice={practice} onResult={onResult} onExit={home}
            onFinish={() => {
              setProgress(p => ({ ...p, lessonsDone: [...new Set([...p.lessonsDone, lesson.id])] }))
              home()
            }} />
        )}
        {course && screen.kind === 'review' && (
          <Review words={screen.words} practice={practice} onResult={onResult} onExit={home} />
        )}
      </main>
      <footer className="credit">
        <p>Sign videos and the moving points on the home page: Hamza Foundation Academy for the Deaf, Lahore (HFAD), CC BY 4.0,
          via sign-language-translator/sign-language-datasets.</p>
        <p>Your camera video stays on this computer: only the body points of each try are kept.</p>
        {status?.avatar && <p>Avatar and its signs: Waleed's text-to-sign module (psl.org.pk signs by FESF, and HFAD).</p>}
      </footer>
    </div>
    </AvatarReady.Provider>
  )
}
