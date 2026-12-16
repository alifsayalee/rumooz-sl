import type { Course, Unit, Word } from '../types'
import type { Progress } from '../lib/store'
import { UI, UNIT_LOOK, wordPicture } from '../lib/pictures'
import { usePlayInView } from '../lib/useInView'
import { Pic } from './Pic'
import { Peep, type PeepName } from './Peep'

const ZIGZAG = [0, 40, 64, 40, 0, -40, -64, -40]          // how far each lesson stone sits from the middle, px
const UNIT_PEEP: PeepName[] = ['learner', 'wheel', 'device', 'cheer', 'doctor', 'teacher', 'thinker']

/**
 * Home: the path. Each unit opens with a coloured banner (its teacher signing in a circle), then its lesson stones
 * zig-zag down, each showing its first sign's picture. Done = gold with a tick, next = bounces with START.
 * Every stone stays open: the order is a suggestion. The right panel shows progress and the teachers.
 */
export function Home({ course, progress, dueCount, avatar, onLesson, onReview }: {
  course: Course; progress: Progress; dueCount: number; avatar: boolean
  onLesson: (id: string) => void; onReview: () => void
}) {
  const all = course.units.flatMap(u => u.lessons)
  const done = progress.lessonsDone
  const next = all.find(l => !done.includes(l.id)) ?? all[0]
  const learned = Object.values(progress.deck).filter(c => c.passes > 0).length
  const firstVideo = course.units.flatMap(u => u.lessons.flatMap(l => l.words)).find(w => w.video_available)
  return (
    <div className="home">
      <section className="path" aria-label="Lessons">
        {course.units.map((u, n) => (
          <UnitBlock key={u.id} unit={u} n={n} done={done} nextId={next?.id} onLesson={onLesson} started={done.length > 0} />
        ))}
        <div className="path-end"><Pic code={UI.trophy} size={72} /><p>Level 1 complete: you can greet, name your family, food, colours and more.</p></div>
      </section>

      <aside className="side">
        <div className="card stats">
          <h3>Your progress</h3>
          <div className="stat"><Pic code={UI.books} size={40} /><div><b>{learned}</b><span>signs learned</span></div></div>
          <div className="stat"><Pic code={UI.star} size={40} /><div><b>{done.length} / {all.length}</b><span>lessons done</span></div></div>
          <div className="stat"><Pic code={UI.muscle} size={40} /><div><b>{dueCount}</b><span>{dueCount === 1 ? 'sign to review' : 'signs to review'}</span></div></div>
          <button className="btn blue wide" disabled={!dueCount} onClick={onReview}>{dueCount ? 'Review now' : 'Nothing to review yet'}</button>
        </div>
        {firstVideo && <TeachersCard word={firstVideo} avatar={avatar} />}
        <div className="card tip">
          <Peep name="device" color="#fff4c2" size={110} />
          <div>
            <h3>Before you sign</h3>
            <p>Sit back so the camera sees you down to the waist, like the teacher. Start and end with your hands down.</p>
          </div>
        </div>
      </aside>
    </div>
  )
}

function UnitBlock({ unit, n, done, nextId, started, onLesson }: {
  unit: Unit; n: number; done: string[]; nextId?: string; started: boolean; onLesson: (id: string) => void
}) {
  const look = UNIT_LOOK[unit.id] ?? UNIT_LOOK.u1
  const teacherWord = unit.lessons.flatMap(l => l.words).find(w => w.video_available)
  return (
    <div className="unit" style={{ ['--unit' as string]: look.color, ['--unit-dark' as string]: look.dark }}>
      <header className="unit-banner">
        <div>
          <p className="unit-no">Unit {n + 1}</p>
          <h2>{unit.title}</h2>
          <p className="unit-goal">{unit.goal}</p>
        </div>
        {teacherWord ? <TeacherCircle word={teacherWord} /> : <Pic code={look.picture} size={84} />}
      </header>
      <div className="stones">
        <Peep name={UNIT_PEEP[n % UNIT_PEEP.length]} color={look.color + '33'} size={150}
          className="stones-peep" />
        {unit.lessons.map((l, i) => {
          const isDone = done.includes(l.id), isNext = l.id === nextId
          const x = ZIGZAG[(i + 2 * n) % ZIGZAG.length]
          return (
            <div key={l.id} className="stone-row" style={{ transform: `translateX(${x}px)` }}>
              {isNext && <span className="start-bubble">{started ? 'NEXT' : 'START'}</span>}
              <button className={`stone ${isDone ? 'done' : ''} ${isNext ? 'next' : ''}`} onClick={() => onLesson(l.id)}
                aria-label={`${l.title}: ${l.words.map(w => w.word).join(', ')}${isDone ? ' (done)' : ''}`}>
                <img src={wordPicture(l.words[0]?.word ?? '')} alt="" width={46} height={46} draggable={false} />
                {isDone && <span className="stone-tick">✓</span>}
              </button>
              <span className="stone-label">
                <b>{l.title}</b>
                <span>{l.words.length} signs</span>
              </span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function TeacherCircle({ word }: { word: Word }) {
  const ref = usePlayInView()
  return (
    <div className="teacher-circle" title={`A teacher signing "${word.word}"`}>
      <video ref={ref} src={word.video} muted loop playsInline preload="auto" />
    </div>
  )
}

function TeachersCard({ word, avatar }: { word: Word; avatar: boolean }) {
  const ref = usePlayInView()
  return (
    <div className="card teachers">
      <h3>Your teachers</h3>
      <div className="teacher-row">
        <div className="teacher-circle small"><video ref={ref} src={word.video} muted loop playsInline preload="auto" /></div>
        <p>Signers of the Hamza Foundation Academy for the Deaf, Lahore, show every word on video.</p>
      </div>
      {avatar && <p className="avatar-note"><Pic code={UI.video} size={28} /> Switch to the avatar from our text-to-sign module any time.</p>}
    </div>
  )
}
