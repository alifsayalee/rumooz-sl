import { useEffect, useState } from 'react'
import { sendTry, testSession } from '../api'
import type { Status, TryResult, Word } from '../types'
import { Compare, Feedback } from './Feedback'
import { MirrorCard } from './MirrorCard'
import { Recorder } from './Recorder'
import { ModelNotice } from './StatusBar'
import { Teacher } from './Teacher'

/** Settings the practice screens share (kept by App in this browser). */
export interface Practice {
  mirrored: boolean; setMirrored: (on: boolean) => void
  mirrorSeen: boolean; onMirrorSeen: () => void
  status: Status | null | undefined
}

/**
 * One sign: the teacher beside the camera; record; then feedback. Every word looks the same to the learner.
 * A graded word gets a verdict from the recogniser; any other word gets the learner's own replay beside the
 * teacher and the learner says whether it matched (no verdict is invented). In a test recording session every
 * try goes to the server, so it is saved with its label.
 * fromMemory: the teacher is hidden until after the try (end-of-lesson recall and review).
 */
export function SignPractice({ word, practice, fromMemory = false, onResult, onNext }: {
  word: Word; practice: Practice; fromMemory?: boolean; onResult: (verdict: string) => void; onNext: () => void
}) {
  const [result, setResult] = useState<TryResult | 'compare' | null>(null)
  const [ownUrl, setOwnUrl] = useState('')
  const [sending, setSending] = useState(false)
  const [error, setError] = useState('')
  const { mirrored } = practice
  const scored = word.graded || testSession() !== null

  useEffect(() => () => { if (ownUrl) URL.revokeObjectURL(ownUrl) }, [ownUrl])

  async function send(video: Blob) {
    setOwnUrl(URL.createObjectURL(video))     // the video stays in this browser for the replay
    if (!scored) { setResult('compare'); return }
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
  if (result === 'compare') {
    return <Compare word={word} ownUrl={ownUrl} mirrored={mirrored}
      onMatch={() => { onResult('pass'); onNext() }} onRetry={() => { onResult('try_again'); setResult(null) }} />
  }
  if (result) {
    return <Feedback word={word} result={result} ownUrl={ownUrl} mirrored={mirrored}
      onRetry={() => setResult(null)} onNext={onNext} />
  }
  return (
    <div className="panel">
      <p className="kicker">{fromMemory ? 'From memory' : 'New sign'}</p>
      <h2>Sign <em>{word.word}</em> <span className="urdu" lang="ur" dir="rtl">{word.urdu}</span></h2>
      {word.roman_urdu && !fromMemory && <span className="roman">{word.roman_urdu}</span>}
      {scored && <ModelNotice status={practice.status} />}
      <div className="compare">
        <figure>
          {fromMemory
            ? <div className="memory-card"><span>{word.word}</span><span className="urdu" lang="ur" dir="rtl">{word.urdu}</span>
                <p>The teacher shows it after your try.</p></div>
            : <Teacher word={word} mirrored={mirrored} />}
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
  return (
    <div className="state wait" role="status" aria-live="polite">
      <span className="spinner" />
      <h3>Checking your sign…</h3>
      <div className="scoring-bar"><div /></div>
    </div>
  )
}
