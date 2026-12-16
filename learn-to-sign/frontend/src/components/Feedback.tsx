import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { TryResult, Word } from '../types'
import { examinerMode } from '../api'
import { Check, Eye, Minus, Question, Retry } from './icons'
import { OwnReplay } from './OwnReplay'
import { Bar } from './Bar'
import { WordHead } from './WordHead'
import { Teacher } from './Teacher'

/** Each verdict is shown by an icon, a word and a colour together, so it never rests on colour alone. */
const VERDICT: Record<string, { title: string; tone: string; icon: ReactNode }> = {
  pass: { title: 'Well done', tone: 'good', icon: <Check size={26} /> },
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
            ? <><button className="text-btn" onClick={onRetry}>Sign again</button><button className="pill big" onClick={onNext}>Continue</button></>
            : <><button className="text-btn" onClick={onNext}>Skip</button><button className="pill big" onClick={onRetry}>Sign again</button></>}
        </div>
      </Bar>
    </div>
  )
}

/**
 * A word the word model does not check (not in its list, or too often mixed up with another sign in the
 * evidence): the learner copies the teacher with the camera on as a mirror. Nothing is recorded or judged,
 * and the learner is not asked to judge it either.
 */
export function PractiseAlong({ word, mirrored, onNext }: { word: Word; mirrored: boolean; onNext: () => void }) {
  return (
    <div className="sign-screen">
      <WordHead word={word} kicker="New sign" />
      <div className="duo">
        <figure><Teacher word={word} mirrored={mirrored} /></figure>
        <figure>
          <LiveCamera mirrored={mirrored} />
          <figcaption className="you-tag">You</figcaption>
        </figure>
      </div>
      <Bar tone="info">
        <div className="verdict" role="status">
          <span className="v-icon"><Eye size={28} /></span>
          <div><h2>Copy the teacher</h2><p>Sign along with the video. The camera checks most signs, but not this one.</p></div>
        </div>
        <div className="bar-actions"><button className="pill big" onClick={onNext}>Next</button></div>
      </Bar>
    </div>
  )
}

/** The camera as a mirror only: nothing is recorded or sent. */
function LiveCamera({ mirrored }: { mirrored: boolean }) {
  const ref = useRef<HTMLVideoElement>(null)
  const [off, setOff] = useState(false)
  useEffect(() => {
    let stream: MediaStream | null = null
    let gone = false
    navigator.mediaDevices?.getUserMedia({ video: true, audio: false })
      .then(s => { if (gone) { s.getTracks().forEach(x => x.stop()); return } stream = s; if (ref.current) ref.current.srcObject = s })
      .catch(() => setOff(true))
    return () => { gone = true; stream?.getTracks().forEach(x => x.stop()) }
  }, [])
  if (off) return <div className="camera state"><p>No camera: just copy the teacher.</p></div>
  return (
    <div className="camera">
      <video ref={ref} className="video" autoPlay muted playsInline style={mirrored ? { transform: 'scaleX(-1)' } : undefined} />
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
