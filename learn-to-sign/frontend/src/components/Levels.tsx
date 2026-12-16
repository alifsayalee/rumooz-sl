import { useState } from 'react'
import type { Course } from '../types'
import { testSession } from '../api'
import { current, isOpen, levels } from '../lib/levels'
import { Arrow, Check, Lock } from './icons'
import { BAND, Peep } from './Peep'

/**
 * All levels, one chapter at a time (game level select: a few levels per page, the current one marked, locked ones
 * greyed with what opens them). A level opens when the one before it is done.
 */
export function Levels({ course, done, onLevel }: { course: Course; done: string[]; onLevel: (id: string) => void }) {
  const all = levels(course)
  const now = current(all, done)
  const [chapter, setChapter] = useState(now?.chapter ?? 0)
  const unit = course.units[chapter]
  const mine = all.filter(l => l.chapter === chapter)
  const chapters = course.units.length
  const testing = testSession() !== null
  return (
    <section className="levels">
      <header className="chapter-head">
        <button className="round" onClick={() => setChapter(chapter - 1)} disabled={chapter === 0} aria-label="Previous chapter"><Arrow left /></button>
        <div className="chapter-title">
          <p className="eyebrow">Chapter {chapter + 1} of {chapters}</p>
          <h1>{unit.title}</h1>
          <p className="muted">{unit.goal}</p>
        </div>
        <button className="round" onClick={() => setChapter(chapter + 1)} disabled={chapter === chapters - 1} aria-label="Next chapter"><Arrow /></button>
      </header>

      <div className="level-row">
        {mine.map(l => {
          const i = l.n - 1
          const isDone = done.includes(l.lesson.id)
          const open = testing || isOpen(all, i, done)        // a test recording session needs every level
          const isNow = l.lesson.id === now?.lesson.id && !isDone
          const state = isDone ? 'done' : isNow ? 'now' : open ? 'open' : 'locked'
          return (
            <button key={l.lesson.id} className={`level ${state}`} disabled={!open} onClick={() => onLevel(l.lesson.id)}
              aria-label={`Level ${l.n}, ${l.lesson.title}${isDone ? ', done' : open ? '' : `, opens after level ${l.n - 1}`}`}>
              <span className="level-n">{l.n}</span>
              <span className="level-title">{l.lesson.title}</span>
              <span className="level-words">{l.lesson.words.map(w => w.word).join(', ')}</span>
              <span className="level-state">
                {state === 'done' && <><Check size={18} /> Done</>}
                {state === 'now' && 'Play'}
                {state === 'open' && 'Play'}
                {state === 'locked' && <><Lock size={16} /> After level {l.n - 1}</>}
              </span>
            </button>
          )
        })}
      </div>

      <div className="chapter-dots" aria-hidden>
        {course.units.map((u, c) => <span key={u.id} className={c === chapter ? 'on' : ''} />)}
      </div>
      <Peep name={BAND[chapter % BAND.length]} height={190} className="chapter-peep" />
    </section>
  )
}
