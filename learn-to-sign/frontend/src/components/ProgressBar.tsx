/** How far into the lesson: a thick rounded bar that fills with a slide. */
export function ProgressBar({ at, total }: { at: number; total: number }) {
  const pct = total ? Math.min(100, (100 * at) / total) : 0
  return (
    <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={total} aria-valuenow={at}
      aria-label={`Step ${Math.min(at + 1, total)} of ${total}`}>
      <div className="progress-fill" style={{ width: `${Math.max(pct, 4)}%` }}><span className="progress-shine" /></div>
    </div>
  )
}
