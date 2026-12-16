import type { Course } from '../types'
import { Check } from './icons'

/**
 * Home: one Continue button (the first lesson not done yet), the review count, and all lessons as a path
 * in teaching order. Every lesson stays open; the order is a suggestion.
 */
export function Home({ course, done, dueCount, onLesson, onReview }: {
  course: Course; done: string[]; dueCount: number; onLesson: (id: string) => void; onReview: () => void
}) {
  const all = course.units.flatMap(u => u.lessons)
  const next = all.find(l => !done.includes(l.id)) ?? all[0]
  const started = done.length > 0
  let number = 0
  return (
    <section>
      <div className="hero">
        <div>
          <h1>Learn Pakistan Sign Language, one sign at a time.</h1>
          <p className="hero-lead">Watch the teacher, sign it to your camera, and see straight away if you got it. Five signs a lesson.</p>
          <div className="hero-actions">
            {next && (
              <button className="btn primary big" onClick={() => onLesson(next.id)}>{started ? 'Continue' : 'Start learning'}</button>
            )}
            <button className="review-chip" onClick={onReview} disabled={!dueCount}>
              <span className="num">{dueCount}</span> {dueCount === 1 ? 'sign to review' : 'signs to review'}
            </button>
          </div>
          {next && <p className="next-up">Next: <b>{next.title}</b> · {next.words.map(w => w.word).join(', ')}</p>}
        </div>
      </div>

      <div className="path">
        <p className="level">Level 1 · Beginner</p>
        {course.units.map((u, n) => (
          <div key={u.id} className="unit">
            <p className="unit-no">Unit {n + 1}</p>
            <h2>{u.title}</h2>
            <p className="unit-goal">{u.goal}</p>
            <ol className="stops">
              {u.lessons.map(l => {
                number += 1
                const isDone = done.includes(l.id), isNext = l.id === next?.id
                return (
                  <li key={l.id}>
                    <button className={`stop ${isDone ? 'done' : ''} ${isNext ? 'next' : ''}`} onClick={() => onLesson(l.id)}>
                      <span className="stop-node" aria-hidden>{isDone ? <Check size={24} /> : number}</span>
                      <span className="stop-text">
                        <span className="stop-title">
                          {l.title}
                          {isNext && <span className="next-pill">{started ? 'Next' : 'Start here'}</span>}
                          {isDone && <span className="badge verified">Done</span>}
                        </span>
                        <span className="stop-words">{l.words.map(w => w.word).join(' · ')}</span>
                      </span>
                    </button>
                  </li>
                )
              })}
            </ol>
          </div>
        ))}
      </div>
    </section>
  )
}
