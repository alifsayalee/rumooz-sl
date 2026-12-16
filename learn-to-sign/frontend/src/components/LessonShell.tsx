import { useState, type ReactNode } from 'react'
import { BarSlot } from '../lib/bar'
import { Close } from './icons'
import { ProgressBar } from './ProgressBar'
import type { Practice } from './SignPractice'

/** A level or a review: close, a thin progress bar and the mirror setting on top; the screen; the action bar. */
export function LessonShell({ at, total, label, practice, onExit, children }: {
  at: number; total: number; label: string; practice: Practice; onExit: () => void; children: ReactNode
}) {
  const [bar, setBar] = useState<HTMLElement | null>(null)
  return (
    <BarSlot.Provider value={bar}>
      <section className="lesson">
        <header className="lesson-top">
          <button className="close" onClick={onExit} aria-label="Leave"><Close size={24} /></button>
          <div className="lesson-progress">
            <span className="lesson-label">{label}</span>
            <ProgressBar at={at} total={total} />
          </div>
          <button className="text-btn small" onClick={() => practice.setMirrored(!practice.mirrored)}
            title="Show the teacher and your camera like a mirror">Mirror {practice.mirrored ? 'on' : 'off'}</button>
        </header>
        <div className="lesson-body">{children}</div>
        <footer className="lesson-bar" ref={setBar} />
      </section>
    </BarSlot.Provider>
  )
}
