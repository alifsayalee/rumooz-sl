import { useEffect, useRef, useState } from 'react'

const MAX_SECONDS = 6          // one word; the server refuses more than 10 s
const COUNTDOWN = 3

type Phase = 'starting' | 'ready' | 'countdown' | 'recording' | 'error'

function recorderType(): string {
  for (const t of ['video/webm;codecs=vp8', 'video/webm', 'video/mp4']) {
    if (MediaRecorder.isTypeSupported(t)) return t
  }
  return ''
}

/**
 * The learner's camera. Shown as a mirror (like looking in a mirror); the recording itself is not
 * mirrored, the same as the recogniser's training videos. Records one try: countdown, then up to
 * MAX_SECONDS, ended by the Stop button or the time limit.
 */
export function Recorder({ mirrored, onDone }: { mirrored: boolean; onDone: (video: Blob) => void }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const recRef = useRef<MediaRecorder | null>(null)
  const tickRef = useRef<ReturnType<typeof setInterval> | undefined>(undefined)
  const [phase, setPhase] = useState<Phase>('starting')
  const [count, setCount] = useState(COUNTDOWN)
  const [error, setError] = useState('')

  useEffect(() => {
    let stopped = false
    navigator.mediaDevices
      .getUserMedia({ video: { width: 640, height: 480, frameRate: { ideal: 25 } }, audio: false })
      .then(stream => {
        if (stopped) { stream.getTracks().forEach(t => t.stop()); return }
        streamRef.current = stream
        if (videoRef.current) videoRef.current.srcObject = stream
        setPhase('ready')
      })
      .catch(e => { setError(String(e)); setPhase('error') })
    return () => {
      stopped = true
      clearInterval(tickRef.current)
      const rec = recRef.current
      if (rec?.state === 'recording') { rec.onstop = null; rec.stop() }      // leaving the page: drop the try
      streamRef.current?.getTracks().forEach(t => t.stop())
    }
  }, [])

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

  return (
    <div className="recorder">
      <div className="camera">
        <video ref={videoRef} className={mirrored ? 'video mirrored' : 'video'} autoPlay muted playsInline />
        <div className="frame-guide" aria-hidden />
        {phase === 'countdown' && <div className="countdown">{count}</div>}
        {phase === 'recording' && <div className="rec-dot">Recording</div>}
      </div>
      {phase === 'error' && <p className="warn">Could not open the camera: {error}</p>}
      {phase === 'starting' && <p className="hint">Opening the camera…</p>}
      {phase === 'ready' && (
        <>
          <p className="hint">Stand so your head, shoulders and both hands are inside the box. Hands down to start.</p>
          <button className="primary big" onClick={start}>Record my sign</button>
        </>
      )}
      {phase === 'countdown' && <p className="hint">Get ready: hands down.</p>}
      {phase === 'recording' && (
        <>
          <p className="hint">Sign it now, then put your hands down.</p>
          <button className="primary big" onClick={() => recRef.current?.stop()}>Stop</button>
        </>
      )}
    </div>
  )
}
