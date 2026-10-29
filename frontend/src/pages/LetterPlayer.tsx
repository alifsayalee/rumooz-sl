import { useEffect, useMemo, useState } from 'react'
import { ClipLoader, buildLookup, pickEntry, planFiles, planSigns, sampleClip, type Clip, type ClipIndex, type SignStep } from '../player'
import { useAvatarStage } from './useAvatarStage'

const loader = new ClipLoader('/clips')

export default function LetterPlayer() {
  const { ref, seq, status, setStatus } = useAvatarStage()
  const [index, setIndex] = useState<ClipIndex | null>(null)
  const [text, setText] = useState('ali')
  const [variant, setVariant] = useState(1)
  const [speed, setSpeed] = useState(1)
  const [now, setNow] = useState<Clip | null>(null)
  const [error, setError] = useState('')
  const [plan, setPlan] = useState<SignStep[]>([])

  useEffect(() => { loader.index().then(setIndex).catch((e) => setError(e.message)) }, [])
  useEffect(() => { if (seq) seq.speed = speed }, [seq, speed])
  useEffect(() => {
    if (!seq) return
    seq.onProgress = (_, clip) => setNow(clip)
    seq.onEnd = () => setStatus('')
  }, [seq, setStatus])

  // debug / screenshot hook:  ?clip=101-english-alphabet/134-a_v1.json&frame=40
  useEffect(() => {
    const q = new URLSearchParams(location.search)
    const file = q.get('clip')
    if (!seq || !file) return
    loader.clip(file).then((c) => {
      setNow(c)
      seq.show(sampleClip(c, Number(q.get('frame') ?? c.active[0])))
    })
  }, [seq])

  const words = useMemo(() => Object.keys(index ?? {}).sort(), [index])
  const lookup = useMemo(() => (index ? buildLookup(index) : null), [index])

  async function playFiles(files: string[]) {
    if (!seq || !files.length) return
    setStatus('loading clips…')
    const clips = await Promise.all(files.map((f) => loader.clip(f)))
    setStatus('')
    seq.play(clips)
  }

  /** button click: one sign */
  function play(gloss: string) {
    if (!index?.[gloss]) return
    setPlan([])
    setError('')
    playFiles([pickEntry(index[gloss], variant).file])
  }

  /** text box: whole-word signs where available, fingerspelling for the rest */
  function signText() {
    if (!index || !lookup) return
    const steps = planSigns(text, index, lookup, variant)
    setPlan(steps)
    const missing = [...new Set(steps.flatMap((s) => (s.kind === 'spell' ? s.missing : [])))]
    setError(missing.length ? `No sign or letter clip for: ${missing.join(' ')} (skipped)` : '')
    playFiles(planFiles(steps))
  }

  return (
    <div className="layout">
      <div className="viewport">
        <div className="canvas-host" ref={ref} />
        {(status || now) && (
          <div className="overlay">
            {status || <>Signing: <b>{now?.english ?? now?.gloss}</b> {now?.urdu && <span dir="rtl"> · {now.urdu}</span>}
              <span className="muted"> (variant {now?.variant})</span></>}
          </div>
        )}
      </div>
      <div className="panel">
        <section>
          <h3>Text to sign</h3>
          <div className="row">
            <input type="text" value={text} onChange={(e) => setText(e.target.value)}
                   onKeyDown={(e) => e.key === 'Enter' && signText()} placeholder="type words, e.g. ali able" />
            <button className="primary" disabled={!seq || !index} onClick={signText}>Sign</button>
          </div>
          <p className="muted">Words with a dictionary sign are signed; other words are fingerspelled.</p>
          {plan.length > 0 && (
            <div className="plan">
              {plan.map((s, i) => s.kind === 'word'
                ? <span key={i} className="chip word" title="dictionary sign">{s.text}</span>
                : <span key={i} className="chip spell" title="fingerspelled">
                    {s.letters.map((l) => l.letter.toUpperCase()).join('-') || s.text}
                    {s.missing.length > 0 && <s className="bad"> {s.missing.join('')}</s>}
                  </span>)}
            </div>
          )}
        </section>
        <section>
          <h3>Options</h3>
          <div className="row">
            <label><input type="radio" checked={variant === 1} onChange={() => setVariant(1)} /> one-handed (v1)</label>
            <label><input type="radio" checked={variant === 2} onChange={() => setVariant(2)} /> two-handed (v2)</label>
          </div>
          <div className="row">
            <label htmlFor="spd">Speed {speed.toFixed(2)}×</label>
            <input id="spd" type="range" min={0.25} max={1.5} step={0.05} value={speed}
                   onChange={(e) => setSpeed(Number(e.target.value))} />
          </div>
        </section>
        <section>
          <h3>Available signs ({words.length})</h3>
          <div className="grid">
            {words.map((w) => (
              <button key={w} disabled={!seq} onClick={() => play(w)}
                      title={(index![w].map((c) => `v${c.variant}: hands ${Math.round((c.quality?.hand_coverage ?? 0) * 100)}%`)).join('\n')}>
                {index![w][0].english ?? w}
              </button>
            ))}
          </div>
        </section>
        {error && <p className="warn">{error}</p>}
        {now?.quality && (
          <p className="muted">Clip quality: {now.quality.reps_found} repetitions found in video,
            hand tracked in {Math.round(now.quality.hand_coverage * 100)}% of frames.</p>
        )}
      </div>
    </div>
  )
}
