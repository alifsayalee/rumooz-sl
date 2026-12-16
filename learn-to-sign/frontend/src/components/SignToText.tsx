import { useEffect, useState } from 'react'
import { recognise, type Recognised } from '../api'
import { BarSlot } from '../lib/bar'
import { Recorder } from './Recorder'

/**
 * Sign to text: sign one word to the camera and read which word it was. The recogniser is Ali's word model
 * (sign-to-text), run by the same server, checks and sign cut as the learning module.
 */
export function SignToText() {
  const [bar, setBar] = useState<HTMLElement | null>(null)
  const [result, setResult] = useState<Recognised | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [mirrored, setMirrored] = useState(() => localStorage.getItem('rumooz-mirror') !== 'off')
  useEffect(() => { localStorage.setItem('rumooz-mirror', mirrored ? 'on' : 'off') }, [mirrored])

  async function send(video: Blob) {
    setBusy(true); setError(''); setResult(null)
    try { setResult(await recognise(video)) } catch (e) { setError(String(e)) } finally { setBusy(false) }
  }
  const closest = result?.top.filter(t => t[1] >= 1).slice(0, 3) ?? []

  return (
    <BarSlot.Provider value={bar}>
      <section className="lesson">
        <header className="top">
          <a className="wordmark" href="/">Rumooz</a>
          <span className="top-note">Sign to text</span>
          <span className="spacer" />
          <button className="text-btn small" onClick={() => setMirrored(!mirrored)}>Mirror {mirrored ? 'on' : 'off'}</button>
        </header>
        <div className="lesson-body">
          <div className="word-head">
            <p className="eyebrow">Sign to text</p>
            <h1 className="word">Sign one word to your camera</h1>
            <span className="roman">Sit back so you are seen down to the waist. Start and end with your hands down.</span>
          </div>
          <div className="duo">
            <figure><Recorder mirrored={mirrored} onDone={send} /></figure>
            <figure>
              <div className={`answer ${result?.verdict ?? ''}`} role="status" aria-live="polite">
                {busy && <><span className="spinner" /><p>Reading your sign…</p></>}
                {!busy && !result && !error && <p className="muted">The word will appear here.</p>}
                {!busy && error && <p>Your sign could not be sent. Check that start_rumooz.bat is still open.</p>}
                {!busy && result?.verdict === 'word' && (
                  <>
                    <p className="eyebrow">You signed</p>
                    <span className="answer-word">{result.word}</span>
                    {result.urdu && <span className="urdu answer-urdu" lang="ur" dir="rtl">{result.urdu}</span>}
                  </>
                )}
                {!busy && result && result.verdict !== 'word' && (
                  <>
                    <p className="answer-msg">{result.message}</p>
                    {result.verdict === 'not_sure' && closest.length > 0 && (
                      <p className="muted">Closest: {closest.map(t => t[2]).join(', ')}</p>
                    )}
                  </>
                )}
              </div>
            </figure>
          </div>
        </div>
        <footer className="lesson-bar" ref={setBar} />
      </section>
    </BarSlot.Provider>
  )
}
