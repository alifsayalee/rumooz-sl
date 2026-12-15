import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { type Clip, type ClipIndex } from '../player'
import { useAvatarStage } from './useAvatarStage'
import { AVATARS, clipLoaderFor, isTuned } from '../avatars'
import synonyms from '../player/signSynonyms.json'
import { HFAD_CREDIT, clipSource, initialUseHfad, isHfadClip, isHfadFile, loadHfadIndex, newHfadLoader, saveUseHfad, signLibrary } from '../signSources'
import { ACCEPT, MAX_OCR_PAGES, extractText, textParagraphs, warmUpOcr, type ExtractedDoc } from '../document/extractText'
import CameraCapture, { preferNativeCamera } from '../document/CameraCapture'
import { coverage, planSentence, sliceSentence, toSentences, tokenKind, type SentencePlan } from '../document/readAlong'
import './documentReader.css'

/**
 * Document reader: upload a PDF / Word .docx / .txt (or paste text). The document is shown on the
 * left and the avatar signs it on the right, one sentence at a time, highlighting the words being
 * signed. Uses the same text -> sign planner as the Sign player (src/player/textToSigns.ts).
 */

const PIPELINES = {
  v1: { label: 'Original', url: '/clips' },
  v3: { label: 'Improved (v3)', url: '/clips_v3' },
  v4: { label: 'Complete signs (v4)', url: '/clips_v4' },
} as const
type PipelineKey = keyof typeof PIPELINES
const PIPELINE_KEY = 'psl-doc-pipeline'

function initialPipeline(): PipelineKey {
  try {
    const saved = localStorage.getItem(PIPELINE_KEY)
    if (saved && saved in PIPELINES) return saved as PipelineKey
  } catch { /* storage not available */ }
  return 'v4'
}

const SAMPLE = `Notice for parents

The school will be closed tomorrow because of heavy rain. Children do not need to come to class.

Classes will start again on Monday morning. Please bring your books and a water bottle. If you have any questions, call the school office.

Thank you.`

/** pause between two sentences (seconds) */
const SENTENCE_GAP = 0.35

/** initialFile: a document attached in the user view (src/user/UserView.tsx) is opened straight away */
export default function DocumentReader({ initialFile, onInitialFileUsed }: { initialFile?: File | null; onInitialFileUsed?: () => void } = {}) {
  const { ref, seq, status, setStatus, avatar } = useAvatarStage()
  const [index, setIndex] = useState<ClipIndex | null>(null)
  const [pipeline, setPipeline] = useState<PipelineKey>(initialPipeline)
  const [tuned, setTuned] = useState(true)
  const loader = useMemo(() => clipLoaderFor(avatar, pipeline, PIPELINES[pipeline].url), [avatar, pipeline])
  const hfadLoader = useMemo(newHfadLoader, [])
  const [hfadIndex, setHfadIndex] = useState<ClipIndex | null>(null)
  const [useHfad, setUseHfad] = useState(initialUseHfad)
  useEffect(() => { loadHfadIndex(hfadLoader).then(setHfadIndex) }, [hfadLoader])
  const clipOf = useMemo(() => clipSource(loader, hfadLoader), [loader, hfadLoader])
  // psl.org.pk signs first; HFAD signs only for words psl.org.pk has no sign for
  const lib = useMemo(() => (index ? signLibrary(index, useHfad ? hfadIndex : null, synonyms) : null), [index, hfadIndex, useHfad])

  const [doc, setDoc] = useState<ExtractedDoc | null>(null)
  const [reading, setReading] = useState('')        // "reading page 3 of 10…"
  const [error, setError] = useState('')
  const [pasting, setPasting] = useState(false)
  const [pasted, setPasted] = useState('')
  const [pasteName, setPasteName] = useState('Pasted text')
  const [ocrNote, setOcrNote] = useState('')        // shown above the text box after OCR
  const [ocrLang, setOcrLang] = useState<'eng' | 'eng+urd'>('eng')
  const abortRef = useRef<AbortController | null>(null)
  const [dragOver, setDragOver] = useState(false)

  const [variant, setVariant] = useState(1)
  const [dropFillers, setDropFillers] = useState(true)
  const [pslOrder, setPslOrder] = useState(true)
  const [showKinds, setShowKinds] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [letterSpeed, setLetterSpeed] = useState(1.2)

  const [cur, setCur] = useState(0)                  // sentence being signed
  const [step, setStep] = useState(-1)               // sign within it
  const [playing, setPlaying] = useState(false)
  const [now, setNow] = useState<Clip | null>(null)
  // plan being played when it differs from plans[sid] (signing started at a clicked word)
  const [playPlan, setPlayPlan] = useState<{ sid: number; plan: SentencePlan } | null>(null)

  const sentences = useMemo(() => (doc ? toSentences(doc.paragraphs) : []), [doc])
  const plans = useMemo<SentencePlan[]>(() => (lib
    ? sentences.map((s) => planSentence(s, lib.index, lib.lookup, { variant, dropFillers, pslOrder })) : []),
  [sentences, lib, variant, dropFillers, pslOrder])
  const cov = useMemo(() => coverage(plans), [plans])
  const paragraphs = useMemo(() => {
    const out: number[][] = []
    for (const s of sentences) (out[s.para] ??= []).push(s.id)
    return out.filter(Boolean)
  }, [sentences])

  // ---- clips index for the chosen processing
  useEffect(() => {
    setIndex(null)
    setError('')
    try { localStorage.setItem(PIPELINE_KEY, pipeline) } catch { /* ignore */ }
    loader.index().then((ix) => { setIndex(ix); setTuned(isTuned(avatar, pipeline, loader)) })
      .catch((e) => setError(pipeline !== 'v1'
        ? `No ${pipeline} clips yet - run: python backend/pipeline/build_clips_${pipeline}.py (${e.message})`
        : e.message))
  }, [pipeline, loader, avatar])
  useEffect(() => { if (seq) seq.speed = speed }, [seq, speed])
  useEffect(() => { if (seq) seq.letterSpeed = letterSpeed }, [seq, letterSpeed])

  // ---- playback: one sentence per Sequencer.play(), then the next one
  const run = useRef(0)                 // bumps on every new play/stop, so stale async work is ignored
  const gapTimer = useRef<number>(0)
  const latest = useRef({ plans, sentences, lib, opts: { variant, dropFillers, pslOrder } })
  latest.current = { plans, sentences, lib, opts: { variant, dropFillers, pslOrder } }

  const stop = useCallback(() => {
    run.current++
    window.clearTimeout(gapTimer.current)
    seq?.stop()
    setPlaying(false)
    setStatus('')
  }, [seq, setStatus])

  /** sign sentence i (from its token `fromToken`, when a word was clicked), then go on with the next sentences */
  const playFrom = useCallback(async (i: number, fromToken = 0) => {
    if (!seq) return
    const id = ++run.current
    window.clearTimeout(gapTimer.current)
    const { plans, sentences, lib, opts } = latest.current
    if (i >= sentences.length) { setPlaying(false); setStep(-1); setNow(null); return }
    setCur(i)
    setStep(-1)
    setPlaying(true)
    let plan = plans[i]
    const s = sentences[i]
    if (plan && fromToken > 0 && lib && s.aligned) {
      // re-plan the rest of the sentence; its word ranges are shifted back onto the whole sentence
      const { sub, offset } = sliceSentence(s, fromToken)
      const p = planSentence(sub, lib.index, lib.lookup, opts)
      plan = { ...p, ranges: p.ranges.map(([a, b]) => [a + offset, b + offset] as [number, number]) }
    }
    setPlayPlan(plan ? { sid: i, plan } : null)
    if (!plan || !plan.files.length) {      // nothing to sign here (only filler words): go on
      gapTimer.current = window.setTimeout(() => { if (run.current === id) playFrom(i + 1) }, 200)
      return
    }
    setStatus('loading signs…')
    let clips: Clip[]
    try {
      clips = await Promise.all(plan.files.map((f) => clipOf(f)))
    } catch (e) {
      if (run.current !== id) return
      setError(`Could not load a sign clip: ${(e as Error).message}`)
      setPlaying(false)
      setStatus('')
      return
    }
    if (run.current !== id) return
    setStatus('')
    // fetch the next sentence's clips while this one plays
    plans[i + 1]?.files.forEach((f) => { clipOf(f).catch(() => {}) })
    seq.onProgress = (k, clip) => { if (run.current === id) { setStep(plan.fileStep[k]); setNow(clip) } }
    seq.onEnd = () => {
      if (run.current !== id) return
      setStep(-1)
      gapTimer.current = window.setTimeout(() => { if (run.current === id) playFrom(i + 1) }, SENTENCE_GAP * 1000)
    }
    seq.play(clips)
  }, [seq, clipOf, setStatus])

  // stop when the document, the options or the page change
  useEffect(() => stop, [stop])
  useEffect(() => { stop(); setStep(-1); setPlayPlan(null) }, [plans, stop])

  // keep the sentence being signed in view
  const docRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    docRef.current?.querySelector(`[data-s="${cur}"]`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [cur])

  // space = play / pause, arrows = previous / next sentence (not while typing)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (!sentences.length || t.closest('input, textarea, select, button')) return
      if (e.key === ' ') { e.preventDefault(); if (playing) stop(); else playFrom(cur) }
      else if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { e.preventDefault(); go(cur + 1) }
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { e.preventDefault(); go(cur - 1) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  function go(i: number) {
    const j = Math.min(Math.max(i, 0), Math.max(sentences.length - 1, 0))
    if (playing) playFrom(j)
    else { setCur(j); setStep(-1) }
  }

  // ---- loading a document
  const openedInitial = useRef(false)
  useEffect(() => {
    if (!initialFile || openedInitial.current) return
    openedInitial.current = true
    open(initialFile)
    onInitialFileUsed?.()
  }, [])   // once, on mount
  async function open(file: File) {
    stop()
    setError('')
    setReading(`reading ${file.name}…`)
    const ac = new AbortController()
    abortRef.current = ac
    try {
      const d = await extractText(file, (m) => { if (!ac.signal.aborted) setReading(m) }, { ocrLang, signal: ac.signal })
      if (ac.signal.aborted) return
      if (!d.paragraphs.length) {
        setError(d.ocr ? 'No text found, even with OCR. Try a sharper photo, taken straight on, with good light.'
          : 'This document has no text.')
        return
      }
      if (d.ocr) {
        // OCR makes mistakes: show the text for checking before the avatar signs it
        setPasted(d.paragraphs.join('\n\n'))
        setPasteName(d.name)
        setOcrNote(`Text read with OCR from ${d.name}${d.pages && d.pages > MAX_OCR_PAGES ? ` (first ${MAX_OCR_PAGES} of ${d.pages} pages)` : ''}.`
          + (d.ocrSkipped ? ` ${d.ocrSkipped} unreadable line${d.ocrSkipped > 1 ? 's' : ''} (photos or drawings) left out.` : '')
          + ' Check it and fix any mistakes, then press "Show and sign".')
        setPasting(true)
        return
      }
      setDoc(d)
      setCur(0)
      setStep(-1)
      setNow(null)
      setPasting(false)
    } catch (e) {
      if (!ac.signal.aborted) setError((e as Error).name === 'AbortError' ? 'Cancelled.' : (e as Error).message)
    } finally {
      if (abortRef.current === ac) { abortRef.current = null; setReading('') }
    }
  }

  /** stop reading a document (OCR stops after the page it is on) */
  function cancelReading() {
    abortRef.current?.abort()
    abortRef.current = null
    setReading('')
    setError('Cancelled.')
  }

  function startPaste() {
    setPasted('')
    setPasteName('Pasted text')
    setOcrNote('')
    setPasting(true)
  }

  function openText(text: string, name: string) {
    const paragraphs = textParagraphs(text)
    if (!paragraphs.length) return
    stop()
    setError('')
    setDoc({ name, kind: 'text', paragraphs })
    setCur(0)
    setStep(-1)
    setNow(null)
    setPasting(false)
  }

  const fileInput = useRef<HTMLInputElement>(null)
  // OCR starts loading while the file picker / camera is open, so it is ready when the photo arrives
  const pickFile = () => { warmUpOcr(ocrLang); fileInput.current?.click() }
  // Take photo: phones open their camera app (cameraInput); laptops get a webcam preview (CameraCapture)
  const cameraInput = useRef<HTMLInputElement>(null)
  const [showCamera, setShowCamera] = useState(false)
  const takePhoto = () => { warmUpOcr(ocrLang); if (preferNativeCamera()) cameraInput.current?.click(); else setShowCamera(true) }
  const onDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const f = e.dataTransfer.files[0]
    if (f) open(f)
  }

  const plan = playPlan && playPlan.sid === cur ? playPlan.plan : plans[cur]
  const active = plan && step >= 0 ? plan.ranges[step] : null
  const pct = (n: number) => (cov.words ? Math.round((100 * n) / cov.words) : 0)
  const ready = !!seq && !!index

  return (
    <div className="doc-layout">
      {/* ---------------- left: the document ---------------- */}
      <div className={`doc-pane${dragOver ? ' drag' : ''}`}
           onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
           onDragLeave={() => setDragOver(false)} onDrop={onDrop}>
        <input ref={fileInput} type="file" accept={ACCEPT} hidden
               onChange={(e) => { const f = e.target.files?.[0]; if (f) open(f); e.target.value = '' }} />
        <input ref={cameraInput} type="file" accept="image/*" capture="environment" hidden
               onChange={(e) => { const f = e.target.files?.[0]; if (f) open(f); e.target.value = '' }} />
        {showCamera && <CameraCapture onPhoto={(f) => { setShowCamera(false); open(f) }} onClose={() => setShowCamera(false)}
                                      onFallback={() => { setShowCamera(false); cameraInput.current?.click() }} />}
        <div className="doc-toolbar">
          {doc ? <>
            <strong className="doc-name" title={doc.name}>{doc.name}</strong>
            <span className="muted">
              {doc.pages ? `${doc.pages} page${doc.pages > 1 ? 's' : ''} · ` : ''}{sentences.length} sentences · {cov.words} words
            </span>
            <span className="spacer" />
            <button onClick={pickFile}>Upload another</button>
            <button onClick={takePhoto}>Take photo</button>
            <button onClick={startPaste}>Paste text</button>
          </> : <strong>Document</strong>}
        </div>

        {reading && <p className="muted doc-msg">{reading}
          {abortRef.current && <> <button className="link" onClick={cancelReading}>Cancel</button></>}</p>}
        {error && <p className="warn doc-msg">{error}</p>}

        {pasting ? (
          <div className="paste-box">
            {ocrNote && <p className="warn ocr-note">{ocrNote}</p>}
            <textarea autoFocus dir="auto" value={pasted} onChange={(e) => setPasted(e.target.value)}
                      placeholder="Paste or type English text here. Leave a blank line between paragraphs." />
            <div className="row">
              <button className="primary" disabled={!pasted.trim()} onClick={() => openText(pasted, pasteName)}>Show and sign</button>
              <button onClick={() => { setPasting(false); setOcrNote('') }}>Cancel</button>
            </div>
          </div>
        ) : !doc ? (
          <div className="drop-zone" onClick={pickFile} role="button" tabIndex={0}
               onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && pickFile()}>
            <div className="drop-icon" aria-hidden>⬆</div>
            <p><b>Upload a document</b> or drop it here</p>
            <p className="muted">PDF, Word (.docx), text (.txt), or a photo or scan (JPG, PNG), up to 25 MB.
              Photos and scanned PDFs are read with OCR. Or take a photo of a page with the camera.
              Everything stays on this device.</p>
            <div className="row center" onClick={(e) => e.stopPropagation()}>
              <button onClick={takePhoto}>Take photo</button>
              <button onClick={startPaste}>Paste text instead</button>
              <button onClick={() => openText(SAMPLE, 'Sample notice')}>Try a sample</button>
            </div>
          </div>
        ) : (
          <div className={`doc-text${showKinds ? ' kinds' : ''}`} ref={docRef}>
            {paragraphs.map((ids, p) => (
              <p key={p}>
                {ids.map((sid) => {
                  const s = sentences[sid]
                  const pl = plans[sid]
                  const isCur = sid === cur
                  return (
                    <span key={sid} data-s={sid} className={`sent${isCur ? ' cur' : ''}`}
                          onClick={() => playFrom(sid)} title="Click a word to sign from there">
                      {s.tokens.map((t, k) => {
                        const on = isCur && active && s.aligned && t.w0 < active[1] && t.w1 > active[0]
                        const kind = showKinds ? tokenKind(t, pl) : null
                        return <span key={k}><span className={`tok${on ? ' now' : ''}${kind ? ` k-${kind}` : ''}`}
                          onClick={(e) => { e.stopPropagation(); playFrom(sid, k) }}>{t.text}</span>{t.space}</span>
                      })}{' '}
                    </span>
                  )
                })}
              </p>
            ))}
          </div>
        )}
      </div>

      {/* ---------------- right: the avatar ---------------- */}
      <div className="avatar-pane">
        <div className="viewport">
          <div className="canvas-host" ref={ref} />
          {(status || now) && (
            <div className="overlay">
              {status || <>Signing: <b>{now?.english ?? now?.gloss}</b>{now?.urdu && <span dir="rtl"> · {now.urdu}</span>}{isHfadClip(now) && <span className="muted"> (HFAD sign)</span>}</>}
            </div>
          )}
        </div>

        <div className="reader-controls">
          <div className="row transport">
            <button onClick={() => go(cur - 1)} disabled={!doc || cur === 0} title="Previous sentence (←)">⏮</button>
            <button className="primary play" disabled={!ready || !doc}
                    onClick={() => (playing ? stop() : playFrom(cur))} title="Play / pause (space)">
              {playing ? '⏸ Pause' : cur > 0 ? '▶ Resume' : '▶ Sign document'}
            </button>
            <button onClick={() => go(cur + 1)} disabled={!doc || cur >= sentences.length - 1} title="Next sentence (→)">⏭</button>
            {doc && <span className="muted">Sentence {Math.min(cur + 1, sentences.length)} / {sentences.length}</span>}
            {doc && cur > 0 && !playing && <button className="link" onClick={() => go(0)}>Start over</button>}
          </div>

          {plan && (
            <div className="plan gloss" title="Signs for this sentence, in the order the avatar signs them">
              {plan.steps.map((st, k) => st.kind === 'drop' || st.kind === 'gap' ? null : (
                <span key={k} className={`chip ${st.kind === 'word' ? 'word' : 'spell'}${st.kind === 'word' && isHfadFile(st.entry.file) ? ' hfad' : ''}${k === step ? ' now' : ''}`}>
                  {st.kind === 'word' ? (isHfadFile(st.entry.file) ? st.text : st.entry.english ?? st.gloss).toUpperCase()
                    : st.letters.map((l) => l.letter.toUpperCase()).join('-') || st.text}
                </span>
              ))}
              {plan.files.length === 0 && <span className="muted">nothing to sign in this sentence</span>}
            </div>
          )}
          {plan?.steps.some((st) => st.kind === 'word' && isHfadFile(st.entry.file)) && <p className="muted credit">Blue = {HFAD_CREDIT}</p>}

          {doc && index && (
            <div className="coverage" title="Share of the document's words">
              <div className="bar">
                <span className="b-sign" style={{ width: `${pct(cov.sign)}%` }} />
                <span className="b-hfad" style={{ width: `${pct(cov.hfad)}%` }} />
                <span className="b-spell" style={{ width: `${pct(cov.spell)}%` }} />
                <span className="b-drop" style={{ width: `${pct(cov.drop + cov.gap)}%` }} />
              </div>
              <span className="muted"><i className="dot b-sign" />{pct(cov.sign)}% signed{cov.hfad > 0 && <> · <i className="dot b-hfad" />{pct(cov.hfad)}% HFAD signs</>} · <i className="dot b-spell" />{pct(cov.spell)}% fingerspelled
                · <i className="dot b-drop" />{pct(cov.drop + cov.gap)}% left out</span>
            </div>
          )}

          <details>
            <summary>Options</summary>
            <div className="opts">
              <div className="row" title="Speed of whole-word signs">
                <label htmlFor="dspd" className="speed-label">Sign speed {speed.toFixed(2)}×</label>
                <input id="dspd" type="range" min={0.25} max={1.5} step={0.05} value={speed} onChange={(e) => setSpeed(Number(e.target.value))} />
              </div>
              <div className="row" title="Speed of fingerspelled letters">
                <label htmlFor="dlspd" className="speed-label">Letter speed {letterSpeed.toFixed(2)}×</label>
                <input id="dlspd" type="range" min={0.25} max={2} step={0.05} value={letterSpeed} onChange={(e) => setLetterSpeed(Number(e.target.value))} />
              </div>
              <label className="muted"><input type="checkbox" checked={showKinds} onChange={(e) => setShowKinds(e.target.checked)} />
                {' '}Mark words in the document by how they are signed</label>
              {showKinds && <p className="muted legend">plain = signed · <span className="k-hfad">blue</span> = HFAD sign · <span className="k-spell">dotted</span> = fingerspelled
                · <span className="k-drop">grey</span> = left out · <span className="k-gap">wavy</span> = no sign yet (skipped)</p>}
              <label className="muted"><input type="checkbox" checked={dropFillers} onChange={(e) => setDropFillers(e.target.checked)} />
                {' '}Leave out filler words (the, is, to…)</label>
              <label className="muted"><input type="checkbox" checked={pslOrder} onChange={(e) => setPslOrder(e.target.checked)} />
                {' '}PSL word order (time first, verb last)</label>
              <label className="muted" title="Words psl.org.pk has no sign for are signed with HFAD signs (blue) instead of being fingerspelled">
                <input type="checkbox" checked={useHfad && !!hfadIndex} disabled={!hfadIndex}
                       onChange={(e) => { saveUseHfad(e.target.checked); setUseHfad(e.target.checked) }} />
                {' '}Fill gaps with HFAD signs{!hfadIndex ? ' (HFAD clips not built)' : useHfad && lib ? ` (+${lib.hfadAdded} words)` : ''}</label>
              <div className="row" title="Language of photos and scanned PDFs (OCR). English + Urdu downloads more data the first time.">
                <span>OCR language:</span>
                <select value={ocrLang} onChange={(e) => setOcrLang(e.target.value as 'eng' | 'eng+urd')}>
                  <option value="eng">English</option>
                  <option value="eng+urd">English + Urdu</option>
                </select>
              </div>
              <div className="row">
                <label><input type="radio" checked={variant === 1} onChange={() => setVariant(1)} /> one-handed (v1)</label>
                <label><input type="radio" checked={variant === 2} onChange={() => setVariant(2)} /> two-handed (v2)</label>
              </div>
              <div className="row" title="Which processed clips the avatar plays">
                <span>Processing:</span>
                {(Object.keys(PIPELINES) as PipelineKey[]).map((k) => (
                  <label key={k}><input type="radio" name="doc-pipeline" checked={pipeline === k} onChange={() => setPipeline(k)} /> {PIPELINES[k].label}</label>
                ))}
              </div>
              {!tuned && index && <p className="warn">These clips were made for Jensen's hands; {AVATARS[avatar].label}'s hands are bigger,
                so two-handed signs may overlap.</p>}
            </div>
          </details>
        </div>
      </div>
    </div>
  )
}
