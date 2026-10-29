import { useEffect, useMemo, useState } from 'react'
import { ClipLoader, sampleClip, type Clip, type ClipIndex, type ClipIndexEntry } from '../player'
import { useAvatarStage } from './useAvatarStage'

const loader = new ClipLoader('/clips')

/** Prefer one-handed (variant 1) or two-handed (variant 2) when a sign has both. */
function pick(entries: ClipIndexEntry[], variant: number) {
  return entries.find((e) => e.variant === variant) ?? entries[0]
}

export default function LetterPlayer() {
  const { ref, seq, status, setStatus } = useAvatarStage()
  const [index, setIndex] = useState<ClipIndex | null>(null)
  const [text, setText] = useState('ali')
  const [variant, setVariant] = useState(1)
  const [speed, setSpeed] = useState(1)
  const [now, setNow] = useState<Clip | null>(null)
  const [error, setError] = useState('')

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

  async function play(glosses: string[]) {
    if (!seq || !index) return
    const missing = glosses.filter((g) => !index[g])
    const found = glosses.filter((g) => index[g])
    setError(missing.length ? `No clip yet for: ${missing.join(', ')}` : '')
    if (!found.length) return
    setStatus('loading clips…')
    const clips = await Promise.all(found.map((g) => loader.clip(pick(index[g], variant).file)))
    setStatus('')
    seq.play(clips)
  }

  const fingerspell = () => play([...text.toLowerCase()].filter((c) => /[a-z]/.test(c)))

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
          <h3>Fingerspell</h3>
          <div className="row">
            <input type="text" value={text} onChange={(e) => setText(e.target.value)}
                   onKeyDown={(e) => e.key === 'Enter' && fingerspell()} placeholder="type a word" />
            <button className="primary" disabled={!seq || !index} onClick={fingerspell}>Sign</button>
          </div>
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
              <button key={w} disabled={!seq} onClick={() => play([w])}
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
