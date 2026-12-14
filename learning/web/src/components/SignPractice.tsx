import { useEffect, useState } from 'react'
import { sendTry } from '../api'
import type { TryResult, Word } from '../types'
import { Feedback } from './Feedback'
import { Recorder } from './Recorder'
import { SignVideo } from './SignVideo'

/** One sign: watch the teacher, record yourself, get feedback, try again or go on. */
export function SignPractice({ word, mirrored, onResult, onNext }: {
  word: Word; mirrored: boolean; onResult: (verdict: string) => void; onNext: () => void
}) {
  const [result, setResult] = useState<TryResult | null>(null)
  const [ownUrl, setOwnUrl] = useState('')
  const [sending, setSending] = useState(false)
  const [error, setError] = useState('')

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

  if (result) {
    return <Feedback word={word} result={result} ownUrl={ownUrl} mirrored={mirrored}
      onRetry={() => setResult(null)} onNext={onNext} />
  }
  return (
    <div className="practice">
      <h2>Your turn: sign <em>{word.word}</em></h2>
      <div className="compare">
        <figure>
          <SignVideo src={word.video} mirrored={mirrored} available={word.video_available} />
          <figcaption>Teacher</figcaption>
        </figure>
        <figure>
          {sending ? <div className="video waiting">Reading your sign…</div> : <Recorder mirrored={mirrored} onDone={send} />}
        </figure>
      </div>
      {error && <p className="warn">Could not send the try: {error}</p>}
      <button className="link" onClick={onNext}>Skip this sign</button>
    </div>
  )
}
