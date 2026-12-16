import type { Status } from '../types'
import { Retry } from './icons'

/** The page cannot reach the local Python server: nothing works until run.bat is started. */
export function ServerDown({ onRetry }: { onRetry: () => void }) {
  return (
    <div className="page-error">
      <div className="state error">
        <span className="icon"><Retry size={26} /></span>
        <h3>Rumooz is not running on this computer</h3>
        <p>Start start_rumooz.bat (or run.bat in the learn-to-sign folder), then try again.</p>
        <button className="pill" onClick={onRetry}>Try again</button>
      </div>
    </div>
  )
}

/**
 * Said plainly before a try when this computer cannot score it: what still works and what does not.
 * Shown on the practice screen only, never on the home page.
 */
export function ModelNotice({ status }: { status: Status | null | undefined }) {
  if (!status) return null
  const s = status.recogniser.state
  if (!status.landmark_model) {
    return <div className="notice" role="status"><p><b>Tries can't be read on this computer.</b> The body-points model is missing: run setup.bat again.</p></div>
  }
  if (s === 'starting') {
    return <div className="notice" role="status"><span className="spinner" style={{ width: 18, height: 18, borderWidth: 2 }} />
      <p><b>The sign checker is starting.</b> This takes a few seconds the first time.</p></div>
  }
  if (s === 'missing_model' || s === 'missing_python' || s === 'failed') {
    return <div className="notice" role="status"><p><b>Scoring is off on this computer.</b> Your try is still checked (are you in the
      picture, did you sign), but not marked right or wrong. {s === 'missing_model' ? 'The word model file is not installed.' : 'The word model could not start.'}</p></div>
  }
  return null
}
