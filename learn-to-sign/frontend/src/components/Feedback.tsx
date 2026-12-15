import type { ReactNode } from 'react'
import type { TryResult, Word } from '../types'
import { Check, Minus, Question, Retry } from './icons'
import { OwnReplay } from './OwnReplay'
import { SignVideo } from './SignVideo'

/** Each verdict is shown by an icon, a word and a colour together, so it never rests on colour alone. */
const VERDICT: Record<string, { title: string; look: string; icon: ReactNode }> = {
  pass: { title: 'Well done', look: 'pass', icon: <Check size={34} /> },
  not_sure: { title: 'Not sure', look: 'not_sure', icon: <Question size={34} /> },
  try_again: { title: 'Try again', look: 'try_again', icon: <Retry size={32} /> },
  no_sign: { title: 'No sign seen', look: 'neutral', icon: <Minus size={32} /> },
  no_model: { title: 'Recorded, not scored', look: 'neutral', icon: <Minus size={32} /> },
  error: { title: 'Something went wrong', look: 'neutral', icon: <Minus size={32} /> },
}

const CHECK_NAMES: Record<string, string> = { framing: 'In the picture', movement: 'Signed (moved, then rested)' }
const TIME_NAMES: Record<string, string> = { points: 'Reading body points', model: 'Word model', total: 'Total' }

/**
 * Feedback after the try (never during it): the verdict, large, with one sentence; then the teacher's video
 * beside the learner's own replay so they can compare. Learners never see percentages: those are in the
 * Examiner view, off by default.
 */
export function Feedback({ word, result, ownUrl, mirrored, examiner, setExaminer, onRetry, onNext }: {
  word: Word; result: TryResult; ownUrl: string; mirrored: boolean
  examiner: boolean; setExaminer: (on: boolean) => void; onRetry: () => void; onNext: () => void
}) {
  const v = VERDICT[result.verdict] ?? VERDICT.error
  const passed = result.verdict === 'pass'
  return (
    <div className="panel feedback">
      <div className={`verdict ${v.look}`} role="status">
        <span className="v-icon">{v.icon}</span>
        <div className="v-text">
          <h2>{v.title}</h2>
          <p>{result.message}</p>
        </div>
      </div>
      <div className="compare">
        <figure>
          <SignVideo src={word.video} mirrored={mirrored} available={word.video_available} />
          <figcaption>Teacher</figcaption>
        </figure>
        <figure>
          <OwnReplay url={ownUrl} overlay={result.overlay} mirrored={mirrored} />
          <figcaption>You, with the points the computer saw</figcaption>
        </figure>
      </div>
      <div className="actions">
        {passed
          ? <><button className="btn primary big" onClick={onNext}>Next</button><button className="btn big" onClick={onRetry}>Sign it again</button></>
          : <><button className="btn primary big" onClick={onRetry}>Sign it again</button><button className="btn big" onClick={onNext}>Next</button></>}
      </div>
      {examiner && <ExaminerView word={word} result={result} />}
      <div className="feedback-foot">
        <label className="switch">
          <input type="checkbox" checked={examiner} onChange={e => setExaminer(e.target.checked)} />
          <span>Examiner view</span>
        </label>
      </div>
    </div>
  )
}

/** For the team and examiners: the model's top five answers, the two checks, and how long each part took. */
function ExaminerView({ word, result }: { word: Word; result: TryResult }) {
  const top = result.top.slice(0, 5)
  return (
    <div className="examiner">
      <div>
        <h4>Top five answers</h4>
        {top.length ? (
          <table><tbody>
            {top.map(([label, pct], i) => (
              <tr key={label} className={label === word.model_label ? 'target' : ''}>
                <td>{i + 1}. {label}{label === word.model_label ? ' (asked)' : ''}<div className="bar"><div style={{ width: `${Math.min(100, pct)}%` }} /></div></td>
                <td className="num">{pct.toFixed(1)} %</td>
              </tr>
            ))}
          </tbody></table>
        ) : <p className="model-line" style={{ border: 0, padding: 0 }}>No model answer for this try.</p>}
      </div>
      <div>
        <h4>Checks</h4>
        <table><tbody>
          {Object.entries(result.checks).map(([name, c]) => (
            <tr key={name}>
              <td>{CHECK_NAMES[name] ?? name}{c.message ? <div style={{ color: 'var(--muted)' }}>{c.message}</div> : null}</td>
              <td className={`num ${c.ok ? 'ok' : 'bad'}`}>{c.ok ? 'pass' : c.code}</td>
            </tr>
          ))}
        </tbody></table>
      </div>
      <div>
        <h4>Timing</h4>
        <table><tbody>
          {Object.entries(result.ms).map(([k, ms]) => (
            <tr key={k}><td>{TIME_NAMES[k] ?? k}</td><td className="num">{(ms / 1000).toFixed(2)} s</td></tr>
          ))}
        </tbody></table>
      </div>
      {result.decision && (
        <p className="model-line">
          First answer: <b>{result.decision.first}</b> at {result.decision.first_pct.toFixed(1)} %. Asked word's place:{' '}
          {result.decision.target_rank ?? 'not in the list'}. Verdict: {result.verdict}.
        </p>
      )}
    </div>
  )
}
