import { useEffect, useRef, useState } from 'react'

/**
 * Mic button (or an audio file) -> POST /api/speech -> English text -> onText(english).
 * The server route (vite.speech.ts) calls Groq Whisper large-v3 in translate mode, so Urdu,
 * English and mixed Urdu/English speech all come back as English.
 * Click once to start, again to stop. Recording stops by itself after MAX_SECONDS.
 */
const MAX_SECONDS = 60
const MIN_SECONDS = 0.6   // shorter clips are usually a mis-click; Whisper invents text on silence

type Props = { disabled?: boolean; onText: (english: string) => void }

function extFor(type: string) {
  return type.includes('mp4') ? 'mp4' : type.includes('ogg') ? 'ogg' : type.includes('wav') ? 'wav' : 'webm'
}

function micError(e: unknown): string {
  const name = (e as { name?: string })?.name
  if (!window.isSecureContext) {
    return 'The microphone only works on https or on localhost. On this computer open http://localhost:5173; ' +
      'on a phone, use "or upload audio" for now.'
  }
  if (name === 'NotAllowedError') return 'Microphone access was blocked - allow it in the browser (address bar) and try again.'
  if (name === 'NotFoundError') return 'No microphone found.'
  return `Could not start the microphone: ${(e as Error)?.message ?? e}`
}

export default function SpeechInput({ disabled, onText }: Props) {
  const [state, setState] = useState<'idle' | 'recording' | 'sending'>('idle')
  const [secs, setSecs] = useState(0)
  const [heard, setHeard] = useState('')
  const [original, setOriginal] = useState('')   // what Whisper wrote, when a second step had to translate it
  const [error, setError] = useState('')
  const rec = useRef<MediaRecorder | null>(null)
  const startedAt = useRef(0)
  const onTextRef = useRef(onText)
  onTextRef.current = onText   // always call the latest callback, even if it changed while recording
  // null = still asking the server; the key box shows only while no key is saved
  const [hasKey, setHasKey] = useState<boolean | null>(null)
  const [keyInput, setKeyInput] = useState('')
  const [keyError, setKeyError] = useState('')
  const [savingKey, setSavingKey] = useState(false)
  const micSupported = !!navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== 'undefined'

  useEffect(() => {
    if (state !== 'recording') return
    const t = setInterval(() => {
      const s = (Date.now() - startedAt.current) / 1000
      setSecs(s)
      if (s >= MAX_SECONDS) stop()
    }, 200)
    return () => clearInterval(t)
  }, [state])
  // release the mic if the page is closed mid-recording
  useEffect(() => () => {
    if (rec.current?.state === 'recording') { rec.current.onstop = null; rec.current.stop() }
    rec.current?.stream.getTracks().forEach((t) => t.stop())
  }, [])

  useEffect(() => {
    fetch('/api/speech/key').then((r) => r.json()).then((d) => setHasKey(!!d.hasKey)).catch(() => setHasKey(false))
  }, [])

  async function saveKey() {
    setSavingKey(true)
    setKeyError('')
    try {
      const r = await fetch('/api/speech/key', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ key: keyInput.trim() }),
      })
      const d = (await r.json().catch(() => ({ error: `Server error ${r.status}` }))) as { hasKey?: boolean; error?: string }
      if (!r.ok || d.error) throw new Error(d.error ?? `Server error ${r.status}`)
      setKeyInput('')
      setError('')
      setHasKey(true)
      // note: saving writes frontend/.env.local, so the dev server restarts and the page may reload once
    } catch (e) {
      setKeyError((e as Error).message)
    } finally {
      setSavingKey(false)
    }
  }

  async function send(audio: Blob, filename: string) {
    setState('sending')
    setError('')
    try {
      const r = await fetch(`/api/speech?filename=${encodeURIComponent(filename)}`, {
        method: 'POST',
        headers: { 'Content-Type': audio.type || 'application/octet-stream' },
        body: audio,
      })
      const data = (await r.json().catch(() => ({ error: `Server error ${r.status}` }))) as
        { text?: string; error?: string; needKey?: boolean; original?: string; warning?: string }
      if (data.needKey) setHasKey(false)   // no key, or Groq rejected it -> show the key box again
      if (!r.ok || data.error) throw new Error(data.error ?? `Server error ${r.status}`)
      const text = (data.text ?? '').trim()
      setHeard(text)
      setOriginal(data.original ?? '')
      if (data.warning) setError(data.warning)
      if (text) onTextRef.current(text)
      else setError('No speech heard - try again, a little closer to the mic.')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setState('idle')
    }
  }

  async function start() {
    setError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } })
      const type = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg'].find((t) => MediaRecorder.isTypeSupported(t))
      const r = new MediaRecorder(stream, type ? { mimeType: type } : undefined)
      const parts: Blob[] = []
      r.ondataavailable = (e) => { if (e.data.size) parts.push(e.data) }
      r.onstop = () => {
        stream.getTracks().forEach((t) => t.stop())
        const seconds = (Date.now() - startedAt.current) / 1000
        const blob = new Blob(parts, { type: (r.mimeType || type || 'audio/webm').split(';')[0] })
        if (seconds < MIN_SECONDS || !blob.size) {
          setState('idle')
          setError('Too short - click Speak, say the sentence, then click Stop.')
          return
        }
        send(blob, `speech.${extFor(blob.type)}`)
      }
      rec.current = r
      startedAt.current = Date.now()
      setSecs(0)
      r.start()
      setState('recording')
    } catch (e) {
      setError(micError(e))
    }
  }

  function stop() {
    if (rec.current?.state === 'recording') rec.current.stop()
  }

  return (
    <section>
      <h3>Speech to sign</h3>
      {hasKey === false && (
        <div className="key-box">
          <label htmlFor="groq-key">Groq API key</label>
          <div className="row">
            <input id="groq-key" type="password" autoComplete="off" spellCheck={false} placeholder="gsk_..."
                   value={keyInput} onChange={(e) => setKeyInput(e.target.value)}
                   onKeyDown={(e) => e.key === 'Enter' && keyInput.trim() && !savingKey && saveKey()} />
            <button className="primary" disabled={!keyInput.trim() || savingKey} onClick={saveKey}>
              {savingKey ? 'Checking…' : 'Save'}
            </button>
          </div>
          <p className="muted">Free key from <a href="https://console.groq.com/keys" target="_blank" rel="noreferrer">console.groq.com/keys</a>.
            It is checked with Groq and saved on the server (frontend/.env.local), not in the browser.</p>
          {keyError && <p className="warn">{keyError}</p>}
        </div>
      )}
      <div className="row">
        {state === 'recording'
          ? <button className="rec" onClick={stop}>■ Stop ({Math.floor(secs)}s)</button>
          : <button className="primary" disabled={disabled || state === 'sending' || !micSupported || !hasKey} onClick={start}
                    title={micSupported ? 'Speak Urdu, English or a mix' : 'This browser cannot record audio'}>
              {state === 'sending' ? 'Translating…' : '🎤 Speak'}
            </button>}
        <label className={`file-btn${disabled || state !== 'idle' || !hasKey ? ' off' : ''}`} title="Send a recorded audio file instead">
          or upload audio
          <input type="file" accept="audio/*,video/webm,video/mp4" hidden disabled={disabled || state !== 'idle' || !hasKey}
                 onChange={(e) => {
                   const f = e.target.files?.[0]
                   e.target.value = ''   // so the same file can be picked again
                   if (f) send(f, f.name)
                 }} />
        </label>
      </div>
      <p className="muted">Speak Urdu, English or a mix. It is turned into English (Whisper large-v3 on Groq),
        then signed like typed text.</p>
      {heard && <p>Heard: <b>{heard}</b>
        {original && <span className="muted" title="Whisper wrote this down without translating; it was translated in a second step"> (from: {original})</span>}</p>}
      {error && <p className="warn">{error}</p>}
    </section>
  )
}
