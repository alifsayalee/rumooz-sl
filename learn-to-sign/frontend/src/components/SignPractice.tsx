import { useEffect, useState } from 'react'
import { sendTry } from '../api'
import type { Status, TryResult, Word } from '../types'
import { Feedback } from './Feedback'
import { MirrorCard } from './MirrorCard'
import { Recorder } from './Recorder'
import { SignVideo } from './SignVideo'
import { ModelNotice } from './StatusBar'

/** Settings the practice screens share (kept by App in this browser). */
export interface Practice {
  mirrored: boolean; setMirrored: (on: boolean) => void
  mirrorSeen: boolean; onMirrorSeen: () => void
  examiner: boolean; setExaminer: (on: boolean) => void
  status: Status | null | undefined
}

/** One sign: watch the teacher, record yourself, get feedback, try again or go on. */
export function SignPractice({ word, practice, review = false, onResult, onNext }: {
  word: Word; practice: Practice; review?: boolean; onResult: (verdict: string) => void; onNext: () => void
}) {
  const [result, setResult] = useState<TryResult | null>(null)
  const [ownUrl, setOwnUrl] = useState('')
  const [sending, setSending] = useState(false)
  const [error, setError] = useState('')
  const { mirrored } = practice

  useEffect(() => () => { if (ownUrl) URL.revokeObjectURL(ownUrl) }, [ownUrl])

  async function send(video: Blob) {
    setOwnUrl(URL.createObjectURL(video))     // the video stays in this browser for the replay
    setSending(true)
    setError('')
    try {
      const r = await sendTry(word.gloss, video)
      setResult(r)
      onResult(r.verdict)
    } catch (e) {
      setError(String(e))
    } finally {
      setSending(false)
    }
  }

  if (!practice.mirrorSeen) {
    return <MirrorCard mirrored={mirrored} setMirrored={practice.setMirrored} onDone={practice.onMirrorSeen} />
  }
  if (result) {
    return <Feedback word={word} result={result} ownUrl={ownUrl} mirrored={mirrored}
      examiner={practice.examiner} setExaminer={practice.setExaminer}
      onRetry={() => setResult(null)} onNext={onNext} />
  }
  return (
    <div className="panel">
      <p className="kicker">{review ? 'Review: sign it from memory' : 'Your turn'}</p>
      <h2>Sign <em>{word.word}</em></h2>
      <ModelNotice status={practice.status} />
      <div className="compare">
        <figure>
          <SignVideo src={word.video} mirrored={mirrored} available={word.video_available} />
          <figcaption>Teacher</figcaption>
        </figure>
        <figure>
          {sending ? <Scoring /> : <Recorder mirrored={mirrored} onDone={send} />}
        </figure>
      </div>
      {error && (
        <div className="notice" role="alert"><p><b>Your try could not be sent.</b> Check that run.bat is still open, then record it again.</p></div>
      )}
      <button className="link" onClick={onNext}>Skip this sign</button>
    </div>
  )
}

/** Shown while the server reads the try (about 3 seconds on a laptop CPU). */
function Scoring() {
  const [t, setT] = useState(0)
  useEffect(() => {
    const id = setInterval(() => setT(x => x + 1), 900)
    return () => clearInterval(id)
  }, [])
  const steps = ['Finding your hands and body', 'Checking that you signed', 'Comparing with the teacher']
  return (
    <div className="state wait" role="status" aria-live="polite">
      <span className="spinner" />
      <h3>Reading your sign…</h3>
      <div className="scoring-bar"><div /></div>
      <ul className="scoring-steps">
        {steps.map((s, i) => <li key={s} className={i < t ? 'done' : ''}><span>{i < t ? '✓' : '·'}</span>{s}</li>)}
      </ul>
    </div>
  )
}
