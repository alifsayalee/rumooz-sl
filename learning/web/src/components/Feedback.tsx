import { useState } from 'react'
import type { TryResult, Word } from '../types'
import { OwnReplay } from './OwnReplay'
import { SignVideo } from './SignVideo'

const HEADLINE: Record<string, string> = {
  pass: 'Well done',
  try_again: 'Try again',
  not_sure: 'Not sure',
  no_sign: 'We did not see a sign',
  no_model: 'Recorded, not scored',
  error: 'Something went wrong',
}

/**
 * Feedback after the try (never during it): the verdict in words, then the teacher's video beside the
 * learner's own replay so they can compare. No percentages are shown to the learner; "Details" is for the
 * team while testing.
 */
export function Feedback({ word, result, ownUrl, mirrored, onRetry, onNext }: {
  word: Word; result: TryResult; ownUrl: string; mirrored: boolean; onRetry: () => void; onNext: () => void
}) {
  const [details, setDetails] = useState(false)
  return (
    <div className={`feedback ${result.verdict}`}>
      <h2>{HEADLINE[result.verdict] ?? result.verdict}</h2>
      <p className="message">{result.message}</p>
      <div className="compare">
        <figure>
          <SignVideo src={word.video} mirrored={mirrored} available={word.video_available} />
          <figcaption>Teacher</figcaption>
        </figure>
        <figure>
          <OwnReplay url={ownUrl} overlay={result.overlay} mirrored={mirrored} />
          <figcaption>You (the lines are the points the computer saw)</figcaption>
        </figure>
      </div>
      <div className="actions">
        <button className="primary" onClick={onRetry}>Sign it again</button>
        <button onClick={onNext}>Next</button>
      </div>
      <button className="link" onClick={() => setDetails(!details)}>{details ? 'Hide details' : 'Details (for testing)'}</button>
      {details && (
        <pre className="details">{JSON.stringify({ top: result.top, decision: result.decision, checks: result.checks, ms: result.ms }, null, 1)}</pre>
      )}
    </div>
  )
}
