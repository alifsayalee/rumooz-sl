import { useEffect, useMemo, useState } from 'react'
import { pickEntry, planFiles, planSigns, sampleClip, type Clip, type ClipIndex, type SignStep } from '../player'
import { useAvatarStage } from './useAvatarStage'
import { AVATARS, clipLoaderFor, isTuned } from '../avatars'
import SpeechInput from '../speech/SpeechInput'
import synonyms from '../player/signSynonyms.json'   // "fridge" -> refrigerator (scripts/build_sign_keys.ts)
// HFAD signs fill words psl.org.pk has no sign for
import { HFAD_CREDIT, clipSource, initialUseHfad, isHfadClip, isHfadFile, loadHfadIndex, newHfadLoader, saveUseHfad, signLibrary } from '../signSources'

// Which processed clips to play: the original pipeline (data/clips), v3 = hand fixes (data/clips_v3,
// backend/pipeline/build_clips_v3.py), v4 = hand fixes + complete signs (data/clips_v4,
// backend/pipeline/build_clips_v4.py). All use the same clip format.
// The avatar picked in the header may have its own clips for a pipeline (see avatars.ts).
const PIPELINES = {
  v1: { label: 'Original', url: '/clips' },
  v3: { label: 'Improved (v3)', url: '/clips_v3' },
  v4: { label: 'Complete signs (v4)', url: '/clips_v4' },
} as const
type PipelineKey = keyof typeof PIPELINES

function initialPipeline(): PipelineKey {
  const q = new URLSearchParams(location.search).get('pipeline')
  if (q && q in PIPELINES) return q as PipelineKey
  try {
    const saved = localStorage.getItem('psl-pipeline')
    if (saved && saved in PIPELINES) return saved as PipelineKey
  } catch { /* storage not available */ }
  return 'v4'   // complete signs, whole library (was 'v1' = 835 clips on a fresh browser: defect D-10, Dec 2026)
}

export default function LetterPlayer() {
  const { ref, seq, status, setStatus, avatar } = useAvatarStage()
  const [index, setIndex] = useState<ClipIndex | null>(null)
  const [text, setText] = useState('ali')
  const [variant, setVariant] = useState(1)
  const [speed, setSpeed] = useState(1)               // word signs
  const [letterSpeed, setLetterSpeed] = useState(1)   // fingerspelled letters
  const [dropFillers, setDropFillers] = useState(true) // leave out "the", "is", "to"... when they have no sign
  const [pslOrder, setPslOrder] = useState(true)       // time first, verb last
  const [now, setNow] = useState<Clip | null>(null)
  const [error, setError] = useState('')
  const [plan, setPlan] = useState<SignStep[]>([])
  const [pipeline, setPipeline] = useState<PipelineKey>(initialPipeline)
  const [tuned, setTuned] = useState(true)
  const loader = useMemo(() => clipLoaderFor(avatar, pipeline, PIPELINES[pipeline].url), [avatar, pipeline])
  const hfadLoader = useMemo(newHfadLoader, [])
  const [hfadIndex, setHfadIndex] = useState<ClipIndex | null>(null)
  const [useHfad, setUseHfad] = useState(initialUseHfad)
  const clipOf = useMemo(() => clipSource(loader, hfadLoader), [loader, hfadLoader])
  useEffect(() => { loadHfadIndex(hfadLoader).then(setHfadIndex) }, [hfadLoader])

  useEffect(() => {
    setIndex(null)
    setPlan([])
    setError('')
    try { localStorage.setItem('psl-pipeline', pipeline) } catch { /* ignore */ }
    loader.index().then((ix) => { setIndex(ix); setTuned(isTuned(avatar, pipeline, loader)) }).catch((e) => setError(pipeline !== 'v1'
      ? `No ${pipeline} clips yet - run: python backend/pipeline/build_clips_${pipeline}.py (${e.message})`
      : e.message))
  }, [pipeline, loader, avatar])
  useEffect(() => { if (seq) seq.speed = speed }, [seq, speed])
  useEffect(() => { if (seq) seq.letterSpeed = letterSpeed }, [seq, letterSpeed])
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
  }, [seq, loader])

  const words = useMemo(() => Object.keys(index ?? {}).sort(), [index])
  // psl.org.pk signs first; HFAD signs only for words psl.org.pk has no sign for
  const lib = useMemo(() => (index ? signLibrary(index, useHfad ? hfadIndex : null, synonyms) : null), [index, hfadIndex, useHfad])
  const lookup = lib?.lookup ?? null

  async function playFiles(files: string[]) {
    if (!seq || !files.length) return
    setStatus('loading clips…')
    const clips = await Promise.all(files.map((f) => clipOf(f)))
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

  /** text box (or speech): whole-word signs where available, fingerspelling for the rest */
  function signText(source = text) {
    if (!lib) return
    const steps = planSigns(source, lib.index, lib.lookup, variant, { dropFillers, pslOrder })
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
              {isHfadClip(now) ? <span className="muted"> (HFAD sign)</span>
                : <span className="muted"> (variant {now?.variant}, {PIPELINES[pipeline].label.toLowerCase()} processing)</span>}</>}
          </div>
        )}
      </div>
      <div className="panel">
        <SpeechInput disabled={!seq || !index} onText={(english) => { setText(english); signText(english) }} />
        <section>
          <h3>Text to sign</h3>
          <div className="row">
            <input type="text" value={text} onChange={(e) => setText(e.target.value)}
                   onKeyDown={(e) => e.key === 'Enter' && signText()} placeholder="type words, e.g. ali able" />
            <button className="primary" disabled={!seq || !index} onClick={() => signText()}>Sign</button>
          </div>
          <p className="muted">Words with a dictionary sign are signed (also as base forms: going → go, books → book);
            filler words without a sign are left out; other words are fingerspelled.
            Orange = no sign yet, skipped.</p>
          <label className="muted" title="PSL has no articles or 'to be'. Untick to fingerspell them instead.">
            <input type="checkbox" checked={dropFillers} onChange={(e) => setDropFillers(e.target.checked)} />
            {' '}Leave out filler words (the, is, to…)
          </label>
          <label className="muted" title="Each clause: time first, verb last, then want/need/like/can, then NOT, then the question word. Untick for English order.">
            <input type="checkbox" checked={pslOrder} onChange={(e) => setPslOrder(e.target.checked)} />
            {' '}PSL word order (time first, verb last)
          </label>
          <label className="muted" title="Words psl.org.pk has no sign for are signed with HFAD signs (blue) instead of being fingerspelled">
            <input type="checkbox" checked={useHfad && !!hfadIndex} disabled={!hfadIndex}
                   onChange={(e) => { saveUseHfad(e.target.checked); setUseHfad(e.target.checked) }} />
            {' '}Fill gaps with HFAD signs{!hfadIndex ? ' (HFAD clips not built)' : useHfad && lib ? ` (+${lib.hfadAdded} words)` : ''}
          </label>
          {plan.length > 0 && (
            <div className="plan">
              {plan.map((s, i) => s.kind === 'word'
                ? <span key={i} className={`chip word${s.via === 'synonym' ? ' syn' : ''}${isHfadFile(s.entry.file) ? ' hfad' : ''}`}
                        title={`${s.text} → ${s.entry.english ?? s.gloss}${s.via ? ` (${s.via})` : ''}${isHfadFile(s.entry.file) ? ' - HFAD sign' : ''}`}>
                    {s.via === 'synonym' ? `${s.text} → ${(s.entry.english ?? s.gloss).toLowerCase()}` : s.text}</span>
                : s.kind === 'drop'
                ? <span key={i} className="chip drop" title="filler word, left out">{s.text}</span>
                : s.kind === 'gap'
                ? <span key={i} className="chip gap" title="no sign for this pronoun in the dictionary yet (PSL points) - skipped">{s.text}?</span>
                : <span key={i} className="chip spell" title="fingerspelled">
                    {s.letters.map((l) => l.letter.toUpperCase()).join('-') || s.text}
                    {s.missing.length > 0 && <s className="bad"> {s.missing.join('')}</s>}
                  </span>)}
            </div>
          )}
          {plan.some((s) => s.kind === 'word' && isHfadFile(s.entry.file)) && <p className="muted">Blue = {HFAD_CREDIT}</p>}
        </section>
        <section>
          <h3>Options</h3>
          <div className="row" title="Which processed clips the avatar plays">
            <span>Processing:</span>
            {(Object.keys(PIPELINES) as PipelineKey[]).map((k) => (
              <label key={k}><input type="radio" name="pipeline" checked={pipeline === k}
                                    onChange={() => setPipeline(k)} /> {PIPELINES[k].label}</label>
            ))}
          </div>
          {!tuned && index && (
            <p className="warn">These clips were made for Jensen's hands. {AVATARS[avatar].label}'s hands are bigger,
              so two-handed signs may show hands overlapping.
              {AVATARS[avatar].tuned.length > 0 && <> Clips made for {AVATARS[avatar].label}:
                {' '}{AVATARS[avatar].tuned.map((p) => PIPELINES[p as PipelineKey]?.label ?? p).join(', ')}
                {AVATARS[avatar].tuned.includes(pipeline) && ` (not built yet - run: python backend/pipeline/build_clips_${pipeline}_${avatar}.py)`}.</>}
            </p>
          )}
          <div className="row">
            <label><input type="radio" checked={variant === 1} onChange={() => setVariant(1)} /> one-handed (v1)</label>
            <label><input type="radio" checked={variant === 2} onChange={() => setVariant(2)} /> two-handed (v2)</label>
          </div>
          <div className="row" title="Speed of whole-word signs">
            <label htmlFor="spd" className="speed-label">Sign speed {speed.toFixed(2)}×</label>
            <input id="spd" type="range" min={0.25} max={1.5} step={0.05} value={speed}
                   onChange={(e) => setSpeed(Number(e.target.value))} />
          </div>
          <div className="row" title="Speed of single letters when a word is fingerspelled (or a letter is played alone)">
            <label htmlFor="lspd" className="speed-label">Letter speed {letterSpeed.toFixed(2)}×</label>
            <input id="lspd" type="range" min={0.25} max={2} step={0.05} value={letterSpeed}
                   onChange={(e) => setLetterSpeed(Number(e.target.value))} />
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
