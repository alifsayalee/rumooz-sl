import { useEffect, useRef, useState } from 'react'
import { ADVICE } from '../lib/coach'
import { UI } from '../lib/pictures'
import { Bar } from './Bar'
import { Pic } from './Pic'
import { useCoach } from '../lib/useCoach'
import { Camera } from './icons'

const MAX_SECONDS = 6          // one word; the server refuses more than 10 s
const COUNTDOWN = 3

type Phase = 'starting' | 'ready' | 'countdown' | 'recording' | 'refused' | 'nocamera'

function recorderType(): string {
  for (const t of ['video/webm;codecs=vp8', 'video/webm', 'video/mp4']) {
    if (MediaRecorder.isTypeSupported(t)) return t
  }
  return ''
}

/**
 * The learner's camera. Shown as a mirror (like looking in a mirror); the recording itself is not
 * mirrored, the same as the recogniser's training videos. Records one try: countdown, then up to
 * MAX_SECONDS, ended by the Stop button or the time limit. Before the try a live coach (lib/useCoach.ts)
 * says how to sit: the recogniser learned from people filmed head to waist, and a learner sitting close to a
 * laptop (elbows out of the picture) is the most common reason for "not sure".
 */
export function Recorder({ mirrored, onDone, onSkip }: { mirrored: boolean; onDone: (video: Blob) => void; onSkip?: () => void }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const recRef = useRef<MediaRecorder | null>(null)
  const tickRef = useRef<ReturnType<typeof setInterval> | undefined>(undefined)
  const [phase, setPhase] = useState<Phase>('starting')
  const [count, setCount] = useState(COUNTDOWN)
  const [attempt, setAttempt] = useState(0)
  const advice = useCoach(videoRef, phase === 'ready')

  useEffect(() => {
    let stopped = false
    setPhase('starting')
    navigator.mediaDevices
      .getUserMedia({ video: { width: 640, height: 480, frameRate: { ideal: 25 } }, audio: false })
      .then(stream => {
        if (stopped) { stream.getTracks().forEach(t => t.stop()); return }
        streamRef.current = stream
        if (videoRef.current) videoRef.current.srcObject = stream
        setPhase('ready')
      })
      .catch(e => setPhase(e?.name === 'NotFoundError' || e?.name === 'OverconstrainedError' ? 'nocamera' : 'refused'))
    return () => {
      stopped = true
      clearInterval(tickRef.current)
      const rec = recRef.current
      if (rec?.state === 'recording') { rec.onstop = null; rec.stop() }      // leaving the page: drop the try
      streamRef.current?.getTracks().forEach(t => t.stop())
    }
  }, [attempt])

  function start() {
    setPhase('countdown')
    let n = COUNTDOWN
    setCount(n)
    tickRef.current = setInterval(() => {
      n -= 1
      setCount(n)
      if (n === 0) { clearInterval(tickRef.current); record() }
    }, 1000)
  }

  function record() {
    const stream = streamRef.current
    if (!stream) return
    const type = recorderType()
    const rec = new MediaRecorder(stream, type ? { mimeType: type } : undefined)
    const parts: Blob[] = []
    rec.ondataavailable = e => { if (e.data.size) parts.push(e.data) }
    rec.onstop = () => { setPhase('ready'); onDone(new Blob(parts, { type: rec.mimeType || 'video/webm' })) }
    recRef.current = rec
    rec.start()
    setPhase('recording')
    setTimeout(() => { if (rec.state === 'recording') rec.stop() }, MAX_SECONDS * 1000)
  }

  if (phase === 'refused' || phase === 'nocamera') {
    return (
      <div className="recorder">
        <div className="state error" role="alert">
          <span className="icon"><Camera /></span>
          <h3>{phase === 'refused' ? 'The camera is blocked' : 'No camera found'}</h3>
          <p>{phase === 'refused'
            ? 'Click the camera icon in the browser’s address bar, choose Allow, then try again.'
            : 'Plug in a camera or close other apps that are using it, then try again.'}</p>
          <button className="btn primary" onClick={() => setAttempt(a => a + 1)}>Try again</button>
        </div>
      </div>
    )
  }
  return (
    <div className="recorder">
      <div className="camera">
        <video ref={videoRef} className={mirrored ? 'video mirrored' : 'video'} autoPlay muted playsInline />
        {phase === 'starting'
          ? <div className="state wait" style={{ position: 'absolute', inset: 0 }}><span className="spinner" /><p>Opening the camera…</p></div>
          : <div className={`frame-guide ${advice === 'good' ? 'ok' : ''}`} aria-hidden />}
        {phase === 'ready' && advice && (
          <div className={`coach ${advice === 'good' ? 'ok' : 'fix'}`} role="status" aria-live="polite">
            <Pic code={advice === 'good' ? UI.check : UI.ruler} size={26} />{ADVICE[advice]}
          </div>
        )}
        {phase === 'countdown' && <div className="countdown">{count}</div>}
        {phase === 'recording' && <div className="rec-pill"><span className="rec-dot" />Recording</div>}
      </div>
      <Bar>
        {onSkip ? <button className="btn ghost" onClick={onSkip} disabled={phase === 'countdown' || phase === 'recording'}>Skip</button> : <span />}
        <p className="bar-hint">
          {phase === 'ready' && !advice && 'Sit back so you are seen from head to waist. Hands down to start.'}
          {phase === 'countdown' && 'Get ready: hands down.'}
          {phase === 'recording' && 'Sign it now, then put your hands down.'}
        </p>
        {phase === 'recording'
          ? <button className="btn red big" onClick={() => recRef.current?.stop()}>Stop</button>
          : <button className="btn green big" onClick={start} disabled={phase !== 'ready'}><Pic code={UI.camera} size={26} /> Record</button>}
      </Bar>
    </div>
  )
}
