import type { ReactNode } from 'react'
import type { TryResult, Word } from '../types'
import { examinerMode } from '../api'
import { Check, Eye, Minus, Question, Retry } from './icons'
import { OwnReplay } from './OwnReplay'
import { Bar } from './Bar'
import { WordHead } from './WordHead'
import { Teacher } from './Teacher'

/** Each verdict is shown by an icon, a word and a colour together, so it never rests on colour alone. */
const VERDICT: Record<string, { title: string; tone: string; icon: ReactNode }> = {
  pass: { title: 'Nicely done!', tone: 'good', icon: <Check size={30} /> },
  not_sure: { title: 'Not sure', tone: 'unsure', icon: <Question size={30} /> },
  try_again: { title: 'Try again', tone: 'bad', icon: <Retry size={28} /> },
  no_sign: { title: 'No sign seen', tone: 'unsure', icon: <Minus size={28} /> },
  no_model: { title: 'Recorded, not scored', tone: 'neutral', icon: <Minus size={28} /> },
  error: { title: 'Something went wrong', tone: 'neutral', icon: <Minus size={28} /> },
}

/**
 * Feedback after the try (never during it): the teacher beside the learner's own replay, and the verdict in the
 * bottom bar, coloured, with one sentence and the next step, as language apps do. Learners never see percentages
 * or body points: those are for the team, shown only in a test session or with ?examiner in the address.
 */
export function Feedback({ word, result, ownUrl, mirrored, onRetry, onNext }: {
  word: Word; result: TryResult; ownUrl: string; mirrored: boolean; onRetry: () => void; onNext: () => void
}) {
  const examiner = examinerMode()
  const v = VERDICT[result.verdict] ?? VERDICT.error
  const passed = result.verdict === 'pass'
  return (
    <div className="sign-screen">
      <WordHead word={word} kicker={passed ? 'You signed' : 'Compare with the teacher'} />
      <div className="duo">
        <figure><Teacher word={word} mirrored={mirrored} /></figure>
        <figure>
          <OwnReplay url={ownUrl} overlay={examiner ? result.overlay : undefined} mirrored={mirrored} />
          <figcaption className="you-tag">You</figcaption>
        </figure>
      </div>
      {examiner && <ExaminerView word={word} result={result} />}
      <Bar tone={v.tone}>
        <div className="verdict" role="status">
          <span className="v-icon">{v.icon}</span>
          <div><h2>{v.title}</h2><p>{result.message}</p></div>
        </div>
        <div className="bar-actions">
          {passed
            ? <><button className="btn ghost" onClick={onRetry}>Sign again</button><button className="btn green big" onClick={onNext}>Continue</button></>
            : <><button className="btn ghost" onClick={onNext}>Skip</button><button className={`btn big ${v.tone === 'bad' ? 'red' : 'amber'}`} onClick={onRetry}>Sign again</button></>}
        </div>
      </Bar>
    </div>
  )
}

/** A word the app does not grade: the learner's replay beside the teacher, and the learner decides. */
export function Compare({ word, ownUrl, mirrored, onMatch, onRetry }: {
  word: Word; ownUrl: string; mirrored: boolean; onMatch: () => void; onRetry: () => void
}) {
  return (
    <div className="sign-screen">
      <WordHead word={word} kicker="Compare with the teacher" />
      <div className="duo">
        <figure><Teacher word={word} mirrored={mirrored} /></figure>
        <figure>
          <OwnReplay url={ownUrl} mirrored={mirrored} />
          <figcaption className="you-tag">You</figcaption>
        </figure>
      </div>
      <Bar tone="info">
        <div className="verdict" role="status">
          <span className="v-icon"><Eye size={28} /></span>
          <div><h2>Do they match?</h2><p>Watch both. Same hand shape, same place, same movement?</p></div>
        </div>
        <div className="bar-actions">
          <button className="btn ghost" onClick={onRetry}>Try again</button>
          <button className="btn blue big" onClick={onMatch}>It matches</button>
        </div>
      </Bar>
    </div>
  )
}

const CHECK_NAMES: Record<string, string> = { framing: 'In the picture', movement: 'Signed (moved, then rested)' }
const TIME_NAMES: Record<string, string> = { points: 'Reading body points', model: 'Word model', total: 'Total' }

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
