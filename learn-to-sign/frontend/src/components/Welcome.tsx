import type { Level } from '../lib/levels'
import { Band } from './Peep'

/** The first page: the band of people, one sentence, one button. Nothing else competes with it. */
export function Welcome({ next, started, dueCount, onPlay, onLevels, onReview }: {
  next?: Level; started: boolean; dueCount: number; onPlay: () => void; onLevels: () => void; onReview: () => void
}) {
  return (
    <section className="welcome">
      <Band height={210} />
      <h1>Learn Pakistan Sign Language</h1>
      <p className="lead">Watch a signer, sign it to your camera, and see if you got it. One level at a time.</p>
      {next && (
        <button className="pill big" onClick={onPlay}>
          {started ? `Continue · Level ${next.n}` : 'Start level 1'}
        </button>
      )}
      <div className="quiet-links">
        <button className="text-btn" onClick={onLevels}>All levels</button>
        {dueCount > 0 && <button className="text-btn" onClick={onReview}>Practise {dueCount} {dueCount === 1 ? 'sign' : 'signs'}</button>}
      </div>
    </section>
  )
}
