// HFAD-TRIAL: try the HFAD signs (data/hfad, backend/hfad) on the avatar, apart from the main pages.
// Nothing here changes the main pages or their clips. To remove: see README.md in this folder.
import { useEffect, useMemo, useRef, useState } from 'react'
import { buildLookup, normalize, planFiles, planSigns, ClipLoader,
  type Clip as BaseClip, type ClipIndex, type SignStep } from '../player'
import { useAvatarStage } from '../pages/useAvatarStage'
import { clipLoaderFor } from '../avatars'
import './hfadTrial.css'

type Clip = BaseClip & { source_range_s?: [number, number]; source_video?: string; flags?: string[] }

const HFAD_URL = '/hfad_clips'      // served by vite.hfad.ts from data/hfad/clips
const PSL_URL = '/clips_v4'         // the main v4 clips, read only
const TAG = 'hfad:'                 // marks HFAD signs in the mixed index
const FLAG_BELOW = 0.6              // hand tracked in less of the sign than this -> marked

type Mode = 'sign' | 'text'
type Order = 'psl' | 'hfad'

/** One index from both sources; HFAD glosses and files get the "hfad:" prefix. The first source wins a word. */
function mixIndex(psl: ClipIndex, hfad: ClipIndex, order: Order): ClipIndex {
  const h: ClipIndex = Object.fromEntries(Object.entries(hfad).map(([g, es]) =>
    [TAG + g, es.map((e) => ({ ...e, file: TAG + e.file }))]))
  return order === 'psl' ? { ...psl, ...h } : { ...h, ...psl }
}

const isHfad = (gloss: string) => gloss.startsWith(TAG)

const NUMBER_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven',
  'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen', 'twenty']

/** true if the main (psl.org.pk) clips already have this word, also as went/goes/going-style forms */
function knownIn(phrases: Map<string, string>, word: string) {
  const w = normalize(word).replace(/(\d) (?=\d{3}\b)/g, '$1')   // "1 000" (from 1,000) -> "1000"
  if (!w || phrases.has(w)) return true
  if (/^\d+$/.test(w) && Number(w) <= 20 && phrases.has(NUMBER_WORDS[Number(w)])) return true   // "4" = "four"
  return [['ing', ''], ['ing', 'e'], ['ed', ''], ['ed', 'e'], ['ies', 'y'], ['es', ''], ['s', '']]
    .some(([suf, add]) => w.endsWith(suf) && phrases.has(w.slice(0, -suf.length) + add))
}

export default function HfadTrial() {
  const { ref, seq, status, setStatus, avatar } = useAvatarStage()
  const hfadLoader = useMemo(() => new ClipLoader(HFAD_URL), [])
  const pslLoader = useMemo(() => clipLoaderFor(avatar, 'v4', PSL_URL), [avatar])
  const [hfad, setHfad] = useState<ClipIndex | null>(null)
  const [psl, setPsl] = useState<ClipIndex | null>(null)
  const [error, setError] = useState('')
  const [mode, setMode] = useState<Mode>('sign')
  const [filter, setFilter] = useState('')
  const [onlyGaps, setOnlyGaps] = useState(true)
  const [selected, setSelected] = useState('')
  const [clip, setClip] = useState<Clip | null>(null)
  const [videoSrc, setVideoSrc] = useState('')
  const [videoNote, setVideoNote] = useState('')
  const [speed, setSpeed] = useState(1)
  const [text, setText] = useState('i not hungry')
  const [order, setOrder] = useState<Order>('psl')
  const [plan, setPlan] = useState<SignStep[]>([])
  const videoRef = useRef<HTMLVideoElement>(null)
  const stopAt = useRef<number | null>(null)

  useEffect(() => {
    hfadLoader.index().then(setHfad).catch((e) => setError(
      `No HFAD clips yet - run: python backend/hfad/build_clips_hfad.py (${e.message})`))
    pslLoader.index().then(setPsl).catch(() => setPsl({}))     // sentences still work with HFAD only
  }, [hfadLoader, pslLoader])
  useEffect(() => { if (seq) seq.speed = speed; if (videoRef.current) videoRef.current.playbackRate = speed }, [seq, speed])
  useEffect(() => {
    if (!seq) return
    seq.onProgress = (_, c) => setClip(c as Clip)
    seq.onEnd = () => setStatus('')
  }, [seq, setStatus])

  const pslLookup = useMemo(() => (psl ? buildLookup(psl) : null), [psl])
  /** every HFAD sign with the words it has that the main clips do not ("gaps") */
  const allWords = useMemo(() => Object.entries(hfad ?? {})
    .map(([g, es]) => {
      const english = (es[0].english ?? '').split('/').filter(Boolean)
      const gaps = pslLookup ? english.filter((w) => !knownIn(pslLookup.phrases, w)) : english
      return { gloss: g, english, gaps, cov: es[0].quality?.hand_coverage ?? 0, cat: es[0].category ?? '' }
    })
    .filter((w) => w.cat !== 'HFAD Alphabet' && w.english.length > 0), [hfad, pslLookup])
  const gapCount = useMemo(() => allWords.filter((w) => w.gaps.length).length, [allWords])
  const words = useMemo(() => allWords
    .filter((w) => !onlyGaps || w.gaps.length > 0)
    .map((w) => { const ws = onlyGaps ? w.gaps : w.english
      return { ...w, label: ws.slice(0, 3).join('/') + (ws.length > 3 ? '/…' : '') } })
    .filter((w) => !filter || `${w.english.join(' ')} ${w.gloss}`.toLowerCase().includes(filter.toLowerCase()))
    .sort((a, b) => a.label.localeCompare(b.label)), [allWords, onlyGaps, filter])
  const mixed = useMemo(() => (psl && hfad ? mixIndex(psl, hfad, order) : null), [psl, hfad, order])
  const mixedLookup = useMemo(() => (mixed ? buildLookup(mixed) : null), [mixed])

  /** same word in the main (psl.org.pk v4) clips, for side-by-side checking */
  const pslMatch = useMemo(() => {
    const e = hfad?.[selected]?.[0]
    if (!e?.english || !pslLookup) return null
    for (const w of e.english.split('/')) {
      const g = pslLookup.phrases.get(normalize(w))
      if (g && psl?.[g]) return { gloss: g, word: w, file: psl[g][0].file }
    }
    return null
  }, [selected, hfad, psl, pslLookup])

  function loadClip(file: string) {
    return (isHfad(file) ? hfadLoader.clip(file.slice(TAG.length)) : pslLoader.clip(file)) as Promise<Clip>
  }

  /** one sign: avatar + its source video from the same start point */
  async function playOne(file: string, source: 'hfad' | 'psl') {
    if (!seq) return
    setPlan([])
    setStatus('loading clip…')
    try {
      const c = await loadClip(source === 'hfad' ? TAG + file : file)
      setStatus('')
      setClip(c)
      const src = source === 'hfad' ? (c.source_video ? `/hfad_videos/${c.source_video}` : '')
                                    : `/videos/${file.replace(/\.json$/, '.mp4')}`
      setVideoNote(source === 'hfad' ? 'HFAD source video' : 'psl.org.pk source video')
      setVideoSrc(src)
      const v = videoRef.current
      const [a, b] = c.source_range_s ?? [0, c.frames / c.fps]
      stopAt.current = b
      if (v && src) {
        if (!v.src.endsWith(src)) { v.src = src; await new Promise((r) => v.addEventListener('loadedmetadata', r, { once: true })) }
        v.currentTime = a
        v.playbackRate = speed
        void v.play().catch(() => {})
      }
      seq.play([c])
    } catch (e) {
      setStatus('')
      setError((e as Error).message)
    }
  }

  async function signText() {
    if (!seq || !mixed || !mixedLookup) return
    const steps = planSigns(text, mixed, mixedLookup, 1, { pslOrder: false })
    setPlan(steps)
    const missing = [...new Set(steps.flatMap((s) => (s.kind === 'spell' ? s.missing : [])))]
    setError(missing.length ? `No sign or letter clip for: ${missing.join(' ')} (skipped)` : '')
    setVideoSrc('')
    setVideoNote('')
    videoRef.current?.pause()
    setStatus('loading clips…')
    try {
      const clips = await Promise.all(planFiles(steps).map(loadClip))
      setStatus('')
      seq.play(clips)
    } catch (e) {
      setStatus('')
      setError((e as Error).message)
    }
  }

  const sel = hfad?.[selected]?.[0]
  return (
    <div className="ht">
      <div className="ht-stage">
        <div className="ht-pane ht-video">
          <video ref={videoRef} muted playsInline preload="auto" style={{ display: videoSrc ? undefined : 'none' }}
                 onTimeUpdate={(e) => { if (stopAt.current != null && e.currentTarget.currentTime >= stopAt.current) e.currentTarget.pause() }} />
          {!videoSrc && <div className="ht-empty">{mode === 'text'
            ? 'Sentences: avatar only (each sign comes from a different video).'
            : 'Pick a sign: its source video plays here, from the part the clip uses.'}</div>}
          {videoSrc && <span className="ht-label">{videoNote}</span>}
        </div>
        <div className="ht-pane ht-avatar">
          <div className="canvas-host" ref={ref} />
          <span className="ht-label">Avatar{clip ? ` - ${clip.english ?? clip.gloss}` : ''}</span>
          {status && <div className="ht-msg">{status}</div>}
        </div>
      </div>

      <div className="panel">
        <p className="ht-banner">HFAD trial - separate from the main pages. Signs: Hamza Foundation Academy for the
          Deaf (sign-language-datasets, CC BY 4.0).</p>
        <section className="row">
          <label><input type="radio" checked={mode === 'sign'} onChange={() => setMode('sign')} /> Check one sign</label>
          <label><input type="radio" checked={mode === 'text'} onChange={() => setMode('text')} /> Sentence (main + HFAD)</label>
        </section>

        {mode === 'sign' && (
          <section>
            <h3>HFAD signs ({words.length})</h3>
            <label className="ht-check" title="HFAD signs for words the psl.org.pk clips do not have">
              <input type="checkbox" checked={onlyGaps} onChange={(e) => setOnlyGaps(e.target.checked)} />
              only words missing from psl.org.pk ({gapCount} of {allWords.length} signs)
            </label>
            <input type="text" placeholder="filter, e.g. not" value={filter} onChange={(e) => setFilter(e.target.value)} />
            <div className="grid ht-words">
              {words.map((w) => (
                <button key={w.gloss} className={`${w.cov < FLAG_BELOW ? 'flag' : ''} ${w.gloss === selected ? 'active' : ''}`}
                        title={`${w.gloss}\nwords: ${w.english.join(', ')}\nmissing from psl.org.pk: ${w.gaps.join(', ') || '-'}\nhands tracked in ${Math.round(w.cov * 100)}% of the sign`}
                        disabled={!seq} onClick={() => { setSelected(w.gloss); playOne(hfad![w.gloss][0].file, 'hfad') }}>
                  {w.cov < FLAG_BELOW ? '⚠ ' : ''}{w.label}
                </button>
              ))}
            </div>
            <p className="muted">⚠ = hands tracked in under {FLAG_BELOW * 100}% of the sign: check it closely.
              With the box ticked, buttons show only the missing words; hover for all words.</p>
            {sel && (
              <div className="ht-info">
                <div><b>{selected}</b> {sel.urdu && <span dir="rtl"> · {sel.urdu}</span>}</div>
                <div className="muted">words: {sel.english ?? '-'}</div>
                <div className="muted">hands tracked in {Math.round((sel.quality?.hand_coverage ?? 0) * 100)}% of the sign</div>
                {clip?.flags?.map((f, i) => <div key={i} className="warn">{f}</div>)}
                <div className="row">
                  <button className="primary" disabled={!seq} onClick={() => playOne(sel.file, 'hfad')}>Replay HFAD</button>
                  {pslMatch
                    ? <button disabled={!seq} onClick={() => playOne(pslMatch.file, 'psl')}>Play psl.org.pk "{pslMatch.word}"</button>
                    : <span className="muted">not in the main clips</span>}
                </div>
              </div>
            )}
          </section>
        )}

        {mode === 'text' && (
          <section>
            <h3>Sentence</h3>
            <div className="row">
              <input type="text" value={text} onChange={(e) => setText(e.target.value)}
                     onKeyDown={(e) => e.key === 'Enter' && signText()} placeholder="e.g. i not hungry" />
              <button className="primary" disabled={!seq || !mixed} onClick={signText}>Sign</button>
            </div>
            <div className="row">
              <label><input type="radio" checked={order === 'psl'} onChange={() => setOrder('psl')} /> psl.org.pk first, HFAD fills gaps</label>
              <label><input type="radio" checked={order === 'hfad'} onChange={() => setOrder('hfad')} /> HFAD first</label>
            </div>
            <p className="muted">Words are signed in the order typed (no PSL grammar step yet).</p>
            {plan.length > 0 && (
              <>
                <div className="plan">
                  {plan.map((s, i) => s.kind === 'word'
                    ? <span key={i} className={`chip ${isHfad(s.gloss) ? 'hfad' : 'word'}`}
                            title={isHfad(s.gloss) ? `HFAD: ${s.gloss.slice(TAG.length)}` : `psl.org.pk: ${s.gloss}`}>{s.text}</span>
                    : s.kind === 'drop'
                    ? <span key={i} className="chip drop" title="filler word, left out">{s.text}</span>
                    : s.kind === 'gap'
                    ? <span key={i} className="chip gap" title="no sign for this pronoun yet - skipped">{s.text}?</span>
                    : <span key={i} className="chip spell" title="fingerspelled">
                        {s.letters.map((l) => l.letter.toUpperCase()).join('-') || s.text}
                      </span>)}
                </div>
                <div className="ht-legend">
                  <span className="chip word">psl.org.pk</span><span className="chip hfad">HFAD</span>
                  <span className="chip spell">fingerspelled</span>
                </div>
              </>
            )}
          </section>
        )}

        <section className="row">
          <label htmlFor="ht-spd">Speed {speed.toFixed(2)}×</label>
          <input id="ht-spd" type="range" min={0.25} max={1.5} step={0.05} value={speed}
                 onChange={(e) => setSpeed(Number(e.target.value))} />
        </section>
        {avatar !== 'jensen' && <p className="muted">HFAD clips were built for Jensen's hands; on {avatar} two-handed signs may overlap a little.</p>}
        {error && <p className="warn">{error}</p>}
      </div>
    </div>
  )
}
