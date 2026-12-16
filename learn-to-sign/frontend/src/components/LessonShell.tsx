import { useState, type ReactNode } from 'react'
import { BarSlot } from '../lib/bar'
import { Close } from './icons'
import { ProgressBar } from './ProgressBar'

/** A lesson or a review: close and progress on top, the screen, the action bar at the bottom. */
export function LessonShell({ at, total, onExit, children }: { at: number; total: number; onExit: () => void; children: ReactNode }) {
  const [bar, setBar] = useState<HTMLElement | null>(null)
  return (
    <BarSlot.Provider value={bar}>
      <section className="lesson">
        <header className="lesson-top">
          <button className="close" onClick={onExit} aria-label="Leave the lesson"><Close size={26} /></button>
          <ProgressBar at={at} total={total} />
        </header>
        <div className="lesson-body">{children}</div>
        <footer className="lesson-bar" ref={setBar} />
      </section>
    </BarSlot.Provider>
  )
}
