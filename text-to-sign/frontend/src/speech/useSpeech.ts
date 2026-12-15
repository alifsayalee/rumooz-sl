import { useEffect, useRef, useState } from 'react'

/**
 * Speech -> English text for the user view (src/user/UserView.tsx).
 * Same server route as SpeechInput.tsx (POST /api/speech, Groq Whisper large-v3 via vite.speech.ts),
 * without the key box: the Groq key is set once in the Testing area (Sign player).
 * Also gives a live microphone level history for the wave in the record bar.
 */
export const MAX_SECONDS = 60
const MIN_SECONDS = 0.6   // shorter clips are usually a mis-click; Whisper invents text on silence
const BARS = 48

export type SpeechState = 'idle' | 'recording' | 'sending'

function extFor(type: string) {
  return type.includes('mp4') ? 'mp4' : type.includes('ogg') ? 'ogg' : type.includes('wav') ? 'wav' : 'webm'
}

function micError(e: unknown): string {
  const name = (e as { name?: string })?.name
  if (!window.isSecureContext) return 'The microphone only works on https or on localhost. Attach an audio file instead.'
  if (name === 'NotAllowedError') return 'Microphone access was blocked. Allow it in the address bar and try again.'
  if (name === 'NotFoundError') return 'No microphone found.'
  return `Could not start the microphone: ${(e as Error)?.message ?? e}`
}

export function useSpeech(onText: (english: string) => void) {
  const [state, setState] = useState<SpeechState>('idle')
  const [secs, setSecs] = useState(0)
  const [levels, setLevels] = useState<number[]>(() => Array(BARS).fill(0))
  const [error, setError] = useState('')
  const [hasKey, setHasKey] = useState<boolean | null>(null)
  const rec = useRef<MediaRecorder | null>(null)
  const startedAt = useRef(0)
  const cancelled = useRef(false)
  const audio = useRef<{ ctx: AudioContext; timer: number } | null>(null)
  const onTextRef = useRef(onText)
  onTextRef.current = onText
  const supported = typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== 'undefined'

  useEffect(() => {
    fetch('/api/speech/key').then((r) => r.json()).then((d) => setHasKey(!!d.hasKey)).catch(() => setHasKey(false))
  }, [])

  useEffect(() => {
    if (state !== 'recording') return
    const t = setInterval(() => {
      const s = (Date.now() - startedAt.current) / 1000
      setSecs(s)
      if (s >= MAX_SECONDS) stop()
    }, 200)
    return () => clearInterval(t)
  }, [state])

  function stopMeter() {
    if (!audio.current) return
    clearInterval(audio.current.timer)
    audio.current.ctx.close().catch(() => {})
    audio.current = null
  }

  // release the mic if the page is closed mid-recording
  useEffect(() => () => {
    stopMeter()
    if (rec.current?.state === 'recording') { rec.current.onstop = null; rec.current.stop() }
    rec.current?.stream.getTracks().forEach((t) => t.stop())
  }, [])

  async function send(blob: Blob, filename: string) {
    setState('sending')
    setError('')
    try {
      const r = await fetch(`/api/speech?filename=${encodeURIComponent(filename)}`, {
        method: 'POST', headers: { 'Content-Type': blob.type || 'application/octet-stream' }, body: blob,
      })
      const data = (await r.json().catch(() => ({ error: `Server error ${r.status}` }))) as
        { text?: string; error?: string; needKey?: boolean; warning?: string }
      if (data.needKey) setHasKey(false)
      if (!r.ok || data.error) throw new Error(data.needKey ? 'Speech is not set up yet: add a Groq key under Testing.' : data.error ?? `Server error ${r.status}`)
      const text = (data.text ?? '').trim()
      if (text) onTextRef.current(text)
      else setError('No speech heard. Try again, a little closer to the mic.')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setState('idle')
    }
  }

  async function start() {
    setError('')
    if (hasKey === false) { setError('Speech is not set up yet: add a Groq key under Testing.'); return }
    if (!supported) { setError('This browser cannot record audio. Attach an audio file instead.'); return }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } })
      const type = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg'].find((t) => MediaRecorder.isTypeSupported(t))
      const r = new MediaRecorder(stream, type ? { mimeType: type } : undefined)
      const parts: Blob[] = []
      r.ondataavailable = (e) => { if (e.data.size) parts.push(e.data) }
      r.onstop = () => {
        stream.getTracks().forEach((t) => t.stop())
        stopMeter()
        if (cancelled.current) { setState('idle'); return }
        const seconds = (Date.now() - startedAt.current) / 1000
        const blob = new Blob(parts, { type: (r.mimeType || type || 'audio/webm').split(';')[0] })
        if (seconds < MIN_SECONDS || !blob.size) { setState('idle'); setError('Too short. Tap the mic, say the sentence, then tap Stop.'); return }
        send(blob, `speech.${extFor(blob.type)}`)
      }
      // live level for the wave: one bar every 100 ms
      try {
        const ctx = new AudioContext()
        const an = ctx.createAnalyser()
        an.fftSize = 512
        ctx.createMediaStreamSource(stream).connect(an)
        const buf = new Float32Array(an.fftSize)
        const timer = window.setInterval(() => {
          an.getFloatTimeDomainData(buf)
          let sum = 0
          for (const v of buf) sum += v * v
          const level = Math.min(1, Math.sqrt(sum / buf.length) * 6)
          setLevels((l) => [...l.slice(1), level])
        }, 100)
        audio.current = { ctx, timer }
      } catch { /* no meter, recording still works */ }
      cancelled.current = false
      rec.current = r
      startedAt.current = Date.now()
      setSecs(0)
      setLevels(Array(BARS).fill(0))
      r.start()
      setState('recording')
    } catch (e) {
      setError(micError(e))
    }
  }

  function stop() { if (rec.current?.state === 'recording') rec.current.stop() }
  function cancel() { cancelled.current = true; stop() }
  /** an audio file attached instead of speaking */
  function sendFile(f: File) {
    if (hasKey === false) { setError('Speech is not set up yet: add a Groq key under Testing.'); return }
    send(f, f.name)
  }

  return { state, secs, levels, error, setError, start, stop, cancel, sendFile }
}
