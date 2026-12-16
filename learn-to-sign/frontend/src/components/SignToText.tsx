import { useEffect, useState } from 'react'
import { getTryWords, recognise, type Recognised, type TryWord } from '../api'
import { BarSlot } from '../lib/bar'
import { Close } from './icons'
import { Recorder } from './Recorder'

/**
 * Sign to text: sign one word to the camera and read which word it was. The recogniser is Ali's word model
 * (sign-to-text), run by the same server, checks and sign cut as the learning module. Like his webcam demo
 * (webcam_word_test.py), a word is shown when the first answer has at least 40 % of the share, otherwise
 * "not sure" with the closest signs. The words to try are only suggestions (his demo list): any sign can be signed.
 */
export function SignToText() {
  const [bar, setBar] = useState<HTMLElement | null>(null)
  const [result, setResult] = useState<Recognised | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(false)
  const [words, setWords] = useState<TryWord[]>([])
  const [mirrored, setMirrored] = useState(() => localStorage.getItem('rumooz-mirror') !== 'off')
  useEffect(() => { localStorage.setItem('rumooz-mirror', mirrored ? 'on' : 'off') }, [mirrored])
  useEffect(() => { getTryWords().then(setWords).catch(() => setWords([])) }, [])

  async function send(video: Blob) {
    setBusy(true); setError(false); setResult(null)
    try { setResult(await recognise(video)) } catch { setError(true) } finally { setBusy(false) }
  }
  const closest = result?.top.filter(t => t[1] >= 1).slice(0, 3) ?? []

  return (
    <BarSlot.Provider value={bar}>
      <section className="lesson s2t">
        <header className="lesson-top">
          <a className="close" href="/" aria-label="Back to Rumooz"><Close size={24} /></a>
          <div className="lesson-progress"><span className="lesson-label">Sign to text</span></div>
          <button className="text-btn small" onClick={() => setMirrored(!mirrored)}>Mirror {mirrored ? 'on' : 'off'}</button>
        </header>
        <div className="lesson-body">
          <div className="s2t-head">
            <h1>Sign one word</h1>
            <p>Start with your hands down, sign one word, and put your hands down again.</p>
          </div>
          <div className="duo">
            <figure><Recorder mirrored={mirrored} onDone={send} /></figure>
            <figure>
              <div className={`answer ${busy || !result ? '' : 'v-' + result.verdict}`} role="status" aria-live="polite">
                {busy && <><span className="spinner" /><p className="muted">Reading your sign…</p></>}
                {!busy && error && <p className="answer-msg">The sign could not be sent. Is the start_rumooz window still open?</p>}
                {!busy && !error && !result && (
                  <>
                    <p className="eyebrow">Words to try</p>
                    <div className="try-words">{words.map(w => <span key={w.word}>{w.word}</span>)}</div>
                  </>
                )}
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
