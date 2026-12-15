import type { Status } from '../types'

/** Says plainly what this computer can and cannot do right now. */
export function StatusBar({ status }: { status: Status | null }) {
  if (!status) return <div className="status warn">Cannot reach the local server. Start it (learn-to-sign/README.md, "Run").</div>
  const notes: string[] = []
  if (!status.landmark_model) notes.push('The MediaPipe model file is missing, so tries cannot be read.')
  if (!status.reference_videos) notes.push('The HFAD reference videos are not downloaded.')
  const s = status.recogniser.state
  if (s === 'missing_model') notes.push('The word model is not installed: your tries are checked (are you in the picture, did you sign) but not scored.')
  else if (s === 'starting') notes.push('The word model is starting…')
  else if (s === 'failed' || s === 'missing_python') notes.push(`The word model could not start (${s}${status.recogniser.error ? ': ' + status.recogniser.error : ''}).`)
  if (!notes.length) return null
  return <div className="status">{notes.map(n => <p key={n}>{n}</p>)}</div>
}
