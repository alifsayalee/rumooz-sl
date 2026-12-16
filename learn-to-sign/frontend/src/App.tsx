import { useEffect, useMemo, useState } from 'react'
import { getCourse, getStatus, testSession } from './api'
import { Home } from './components/Home'
import { Lesson } from './components/Lesson'
import { Pic } from './components/Pic'
import { Review } from './components/Review'
import { ServerDown } from './components/StatusBar'
import { UI } from './lib/pictures'
import { due, record } from './lib/review'
import { load, save, type Progress } from './lib/store'
import { AvatarReady } from './lib/teacherPrefs'
import type { Course, Status, Word } from './types'

type Screen = { kind: 'course' } | { kind: 'lesson'; id: string } | { kind: 'review'; words: Word[] }

/** Settings kept in this browser: mirror view, and whether the mirror card was seen. */
function useFlag(key: string, on: string, initial: boolean) {
  const [v, setV] = useState(() => { const s = localStorage.getItem(key); return s === null ? initial : s === on })
  useEffect(() => localStorage.setItem(key, v ? on : 'off'), [key, on, v])
  return [v, setV] as const
}

/**
 * The page: home is the lesson path between a side rail (Learn, Review, mirror) and a progress panel;
 * a lesson or a review fills the screen with a progress bar on top and an action bar at the bottom.
 * Layout and look: the design plan (Claude Doc "Learn-to-sign: design plan").
 */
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
  const review = () => setScreen({ kind: 'review', words: dueWords })
  const learning = screen.kind !== 'course'

  return (
    <AvatarReady.Provider value={!!status?.avatar}>
      <div className={learning ? 'app learning' : 'app'}>
        {testSession() && (
          <div className="test-banner">
            Test recording: every try is saved as <b>{testSession() === 'sign' ? 'a real sign of the word shown' : 'NOT a sign (resting, scratching, waving…)'}</b>.
          </div>
        )}
        {!learning && (
          <nav className="rail" aria-label="Rumooz">
            <button className="brand" onClick={home} aria-label="Rumooz home">
              <Pic code={UI.hand} size={40} />
              <span>rumooz</span>
            </button>
            <button className="rail-item on" onClick={home}><Pic code={UI.books} size={34} />Learn</button>
            <button className="rail-item" onClick={review} disabled={!dueWords.length}>
              <Pic code={UI.muscle} size={34} />Review
              {dueWords.length > 0 && <span className="rail-count">{dueWords.length}</span>}
            </button>
            <span className="rail-spacer" />
            <label className="rail-switch" title="Show the teacher and your camera like a mirror">
              <input type="checkbox" checked={mirrored} onChange={e => setMirrored(e.target.checked)} />
              <span className="knob" />
              <span><Pic code={UI.mirror} size={24} /> Mirror view</span>
            </label>
          </nav>
        )}
        <main className="main">
          {(error || status === null) && !course && <ServerDown onRetry={loadCourse} />}
          {course && screen.kind === 'course' && (
            <Home course={course} progress={progress} dueCount={dueWords.length} avatar={!!status?.avatar}
              onLesson={id => setScreen({ kind: 'lesson', id })} onReview={review} />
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
      </div>
    </AvatarReady.Provider>
  )
}
