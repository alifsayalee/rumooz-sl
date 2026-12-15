/** Where the learner is in a lesson: one dot per screen, the current one long. */
export function StepDots({ at, total }: { at: number; total: number }) {
  return (
    <div className="dots" role="progressbar" aria-valuemin={1} aria-valuemax={total} aria-valuenow={at + 1}
      aria-label={`Step ${at + 1} of ${total}`}>
      {Array.from({ length: total }, (_, i) => <span key={i} className={`dot ${i < at ? 'past' : i === at ? 'now' : ''}`} />)}
    </div>
  )
}
