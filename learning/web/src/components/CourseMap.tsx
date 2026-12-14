import type { Course } from '../types'

/** All units and lessons, in teaching order. Every lesson is open; the order is a suggestion. */
export function CourseMap({ course, done, dueCount, onLesson, onReview }: {
  course: Course; done: string[]; dueCount: number; onLesson: (id: string) => void; onReview: () => void
}) {
  const firstOpen = course.units.flatMap(u => u.lessons).find(l => !done.includes(l.id))?.id
  return (
    <section className="course">
      <div className="review-box">
        <div>
          <h2>Review</h2>
          <p>{dueCount ? `${dueCount} sign${dueCount === 1 ? '' : 's'} to practise again.` : 'Nothing due. Start or continue a lesson.'}</p>
        </div>
        <button className="primary" disabled={!dueCount} onClick={onReview}>Review now</button>
      </div>
      {course.units.map((u, n) => (
        <div key={u.id} className="unit">
          <h2><span className="unit-no">Unit {n + 1}</span> {u.title}</h2>
          <p className="goal">{u.goal}</p>
          <div className="lessons">
            {u.lessons.map(l => (
              <button key={l.id} onClick={() => onLesson(l.id)}
                className={`lesson-card ${done.includes(l.id) ? 'done' : ''} ${l.id === firstOpen ? 'next' : ''}`}>
                <span className="lesson-title">{done.includes(l.id) ? '✓ ' : ''}{l.title}</span>
                <span className="lesson-words">{l.words.map(w => w.word).join(' · ')}</span>
                {l.id === firstOpen && <span className="badge">Start here</span>}
              </button>
            ))}
          </div>
        </div>
      ))}
      <p className="small">{course.status}</p>
    </section>
  )
}
