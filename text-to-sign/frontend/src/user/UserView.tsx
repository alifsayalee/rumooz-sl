import { useEffect, useMemo, useRef, useState, type ChangeEvent, type ReactNode } from 'react'
import { Color } from 'three'
import { planFiles, planSigns, type Clip, type ClipIndex, type SignStep } from '../player'
import { useAvatarStage } from '../pages/useAvatarStage'
import { AVATARS, AVATAR_KEYS, clipLoaderFor, type AvatarKey } from '../avatars'
import synonyms from '../player/signSynonyms.json'
import { clipSource, loadHfadIndex, newHfadLoader, signLibrary } from '../signSources'
import { IMAGE_EXT, MAX_OCR_PAGES, extractText, textParagraphs } from '../document/extractText'
import { readPhotoText } from './photoText'
import CameraCapture, { preferNativeCamera } from '../document/CameraCapture'
import { useSpeech, MAX_SECONDS } from '../speech/useSpeech'
import { typedToEnglish } from './typedText'
import { useReadAlong } from './useReadAlong'
import '../pages/documentReader.css'   // only for the camera window (CameraCapture)
import './userView.css'

/**
 * Clean view for end users (the default page). Type, speak or attach -> the avatar signs.
 * Attach: a document (PDF, Word, text) or a photo of text opens a reading view here (document left, avatar right,
 * the sentence and word being signed highlighted); photos are read by a Groq vision model (photoText.ts; the in-browser
 * Tesseract reader is the fallback) and shown for checking first;
 * a voice note is signed like speech.
 * Fixed choices, all of which can still be changed in the Testing area (App.tsx):
 * complete-sign clips (v4, the avatar's own folder when it has one), filler words left out,
 * HFAD signs filling psl.org.pk gaps. PSL word order is on by default and can be turned off in Settings.
 * Design: claude.ai Design canvas "Rumooz text-to-sign user view" (Dec 2026), screens 1-9.
 */

const PIPELINE = 'v4'
const PIPELINE_URL = '/clips_v4'
const SPEEDS = [0.5, 0.75, 1, 1.25, 1.5]
const AUDIO_EXT = /\.(mp3|m4a|wav|ogg|oga|opus|webm|mp4|aac|flac)$/i
const DOC_ACCEPT = '.pdf,.docx,.txt,.md,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain'
const EXAMPLES = ['Assalam o alaikum', 'Where is the hospital?', 'My name is Ali']
/** shown in the check step when the online reader translated the photo's text */
const LANG_NOTE: Record<string, string> = {
  ur: 'The photo was in Urdu, so its text is shown here in English.',
  mixed: 'The photo mixed Urdu and English, so its text is shown here in English.',
  other: 'The photo was not in English, so its text is shown here in English.',
}

export const BACKGROUNDS = [
  { name: 'Light grey', hex: '#e9eef0' }, { name: 'White', hex: '#ffffff' }, { name: 'Soft green', hex: '#dcebe4' },
  { name: 'Sky', hex: '#dbe7f5' }, { name: 'Sand', hex: '#f1e6d6' }, { name: 'Charcoal', hex: '#1f2529' },
]

type Settings = { speed: number; letterSpeed: number; hands: 1 | 2; captions: boolean; bg: string | null; pslOrder: boolean; groqText: boolean }
const SETTINGS_KEY = 'psl-user-settings'
const DEFAULTS: Settings = { speed: 1, letterSpeed: 1, hands: 1, captions: true, bg: null, pslOrder: true, groqText: true }

function loadSettings(): Settings {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? '{}') } } catch { return DEFAULTS }
}
const hex = (n: number) => '#' + n.toString(16).padStart(6, '0')
const isAudio = (f: File) => f.type.startsWith('audio/') || f.type.startsWith('video/') || AUDIO_EXT.test(f.name)
const isImage = (f: File) => f.type.startsWith('image/') || IMAGE_EXT.some((e) => f.name.toLowerCase().endsWith(`.${e}`))

type Shown = Extract<SignStep, { kind: 'word' | 'spell' }>
type Plan = { steps: Shown[]; stepOfClip: number[] }
/** type = typing / speaking; loading = reading a file; check = text to check or edit before signing; read = reading view */
type Mode = 'type' | 'loading' | 'check' | 'read'
/** ocr: the text was read from a picture (may contain mistakes); via: who read it */
type Attached = { name: string; photo: boolean; camera: boolean; url?: string; raw: File; ocr: boolean; via?: 'groq' | 'device' }

type Props = {
  onAvatar: (k: AvatarKey) => void
  onTesting: () => void
  settingsOpen: boolean
  setSettingsOpen: (open: boolean) => void
}

export default function UserView({ onAvatar, onTesting, settingsOpen, setSettingsOpen }: Props) {
  const { ref, seq, stage, status, avatar } = useAvatarStage()
  const [settings, setSettings] = useState<Settings>(loadSettings)
  const set = (p: Partial<Settings>) => setSettings((s) => {
    const n = { ...s, ...p }
    try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(n)) } catch { /* ignore */ }
    return n
  })
  const bg = settings.bg ?? hex(AVATARS[avatar].background)

  const loader = useMemo(() => clipLoaderFor(avatar, PIPELINE, PIPELINE_URL), [avatar])
  const hfadLoader = useMemo(newHfadLoader, [])
  const clipOf = useMemo(() => clipSource(loader, hfadLoader), [loader, hfadLoader])
  const [index, setIndex] = useState<ClipIndex | null>(null)
  const [hfadIndex, setHfadIndex] = useState<ClipIndex | null>(null)
  const [loadError, setLoadError] = useState('')
  useEffect(() => { loader.index().then(setIndex).catch((e) => setLoadError(`Could not load the signs (${e.message}).`)) }, [loader])
  useEffect(() => { loadHfadIndex(hfadLoader).then(setHfadIndex) }, [hfadLoader])
  const lib = useMemo(() => (index ? signLibrary(index, hfadIndex, synonyms) : null), [index, hfadIndex])

  // ---- typing / speaking
  const [text, setText] = useState('')
  const [plan, setPlan] = useState<Plan | null>(null)
  const planRef = useRef<Plan | null>(null)
  const [cur, setCur] = useState(-1)          // step being signed
  const [now, setNow] = useState<Clip | null>(null)
  const [playing, setPlaying] = useState(false)
  const [paused, setPaused] = useState(false)
  const [loading, setLoading] = useState(false)
  const [note, setNote] = useState('')
  const [translating, setTranslating] = useState(false)   // typed text is with Groq
  const [asEnglish, setAsEnglish] = useState('')           // Groq's English for the typed text, when it differs
  const [groqWhy, setGroqWhy] = useState('')               // why the typed text was signed without Groq
  const lastClips = useRef<Clip[]>([])
  const bar = useRef<HTMLDivElement>(null)

  // ---- documents and photos
  const ra = useReadAlong(seq, lib, clipOf, settings.hands, settings.pslOrder)
  const [mode, setMode] = useState<Mode>('type')
  const [file, setFile] = useState<Attached | null>(null)
  const [loadMsg, setLoadMsg] = useState('')
  const [checkText, setCheckText] = useState('')
  const [ocrLang, setOcrLang] = useState<'eng' | 'eng+urd'>('eng')
  const [ocrInfo, setOcrInfo] = useState('')
  const [menuOpen, setMenuOpen] = useState(false)
  const [showCamera, setShowCamera] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const abortRef = useRef<AbortController | null>(null)
  const autoStart = useRef(false)
  const docInput = useRef<HTMLInputElement>(null)
  const photoInput = useRef<HTMLInputElement>(null)
  const cameraInput = useRef<HTMLInputElement>(null)
  const audioInput = useRef<HTMLInputElement>(null)
  const docRef = useRef<HTMLDivElement>(null)
  const docMode = mode !== 'type'

  const speech = useSpeech((english) => { setText(english); signText(english) })

  // avatar background
  useEffect(() => { if (stage) stage.scene.background = new Color(bg) }, [stage, bg])
  // narrow (portrait) stage, e.g. a phone: move the camera back so both arms and the signing space stay in view
  useEffect(() => {
    const el = ref.current
    if (!stage || !el) return
    const baseCam = stage.camera.position.clone()
    const baseTarget = stage.controls.target.clone()
    const fit = () => {
      const aspect = (el.clientWidth || 1) / (el.clientHeight || 1)
      const k = Math.min(Math.max(1, 0.8 / aspect), 1.8)
      // look a little lower when zoomed out, so the avatar sits above the controls dock at the bottom
      const target = baseTarget.clone().setY(baseTarget.y - 0.45 * (k - 1))
      stage.controls.target.copy(target)
      stage.camera.position.copy(target).addScaledVector(baseCam.clone().sub(baseTarget), k)
      stage.controls.update()
    }
    const ro = new ResizeObserver(fit)
    ro.observe(el)
    fit()
    return () => ro.disconnect()
  }, [stage, ref])
  // speeds
  useEffect(() => { if (seq) seq.speed = settings.speed }, [seq, settings.speed])
  useEffect(() => { if (seq) seq.letterSpeed = settings.letterSpeed }, [seq, settings.letterSpeed])
  // progress line (current sentence / text)
  useEffect(() => {
    if (!seq || !stage) return
    return stage.onFrame(() => { if (bar.current) bar.current.style.width = `${seq.progress * 100}%` })
  }, [seq, stage])
  // Esc closes the settings and the attach menu
  useEffect(() => {
    if (!settingsOpen && !menuOpen) return
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') { setSettingsOpen(false); setMenuOpen(false) } }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [settingsOpen, menuOpen, setSettingsOpen])
  // reading view: space = play / pause, arrows = previous / next sentence (not while typing or on a button)
  useEffect(() => {
    if (mode !== 'read') return
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, textarea, select, button, label')) return
      if (e.key === ' ') { e.preventDefault(); ra.toggle() }
      else if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { e.preventDefault(); ra.go(ra.cur + 1) }
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { e.preventDefault(); ra.go(ra.cur - 1) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })
  // reading view: start signing as soon as the document is planned; keep the sentence being signed in view
  useEffect(() => {
    if (mode === 'read' && autoStart.current && ra.plans.length) { autoStart.current = false; ra.playFrom(0) }
  }, [mode, ra.plans])   // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    docRef.current?.querySelector(`[data-s="${ra.cur}"]`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [ra.cur])
  // free the photo preview when it is replaced or closed
  const fileUrl = file?.url
  useEffect(() => () => { if (fileUrl) URL.revokeObjectURL(fileUrl) }, [fileUrl])

  // ---------------- typing / speaking
  function stopTyping() {
    seq?.stop()
    setPlaying(false); setPaused(false); setPlan(null); planRef.current = null
  }

  async function playClips(clips: Clip[]) {
    if (!seq || !clips.length) return
    lastClips.current = clips
    seq.onProgress = (i, clip) => { setNow(clip); setCur(planRef.current?.stepOfClip[i] ?? -1) }
    seq.onEnd = () => { setPlaying(false); setPaused(false); setCur(Infinity) }
    seq.play(clips)
    setPlaying(true)
    setPaused(false)
  }

  /** typed text: Groq first (Urdu, Roman Urdu, mixed, spelling -> simple English); if Groq fails, the text as typed */
  async function signTyped() {
    const typed = text.trim()
    if (!lib || !seq || !typed || translating) return
    if (!settings.groqText) { signText(typed); return }     // Settings: typed text signed as typed, nothing sent
    setTranslating(true)
    const { english, why } = await typedToEnglish(typed)
    setTranslating(false)
    signText(english ?? typed, english && english.toLowerCase() !== typed.toLowerCase() ? english : '', why)
  }

  async function signText(source = text, readAs = '', notGroq = '') {
    if (!lib || !seq || !source.trim()) return
    setNote('')
    setAsEnglish(readAs)
    setGroqWhy(notGroq)
    const all = planSigns(source, lib.index, lib.lookup, settings.hands, { dropFillers: true, pslOrder: settings.pslOrder })
    const steps = all.filter((s): s is Shown => s.kind === 'word' || (s.kind === 'spell' && s.letters.length > 0))
    const missing = [...new Set(all.flatMap((s) => (s.kind === 'spell' ? s.missing : [])))]
    if (missing.length) setNote(`Can't sign: ${missing.join(' ')}`)
    if (!steps.length) { setPlan(null); setNote('Nothing to sign in that text.'); return }
    const stepOfClip = steps.flatMap((s, i) => Array(s.kind === 'word' ? 1 : s.letters.length).fill(i) as number[])
    const p = { steps, stepOfClip }
    planRef.current = p
    setPlan(p)
    setCur(-1)
    setLoading(true)
    try {
      const clips = await Promise.all(planFiles(steps).map((f) => clipOf(f)))
      playClips(clips)
    } catch (e) {
      setNote(`Could not load a sign (${(e as Error).message}).`)
    } finally {
      setLoading(false)
    }
  }

  function togglePause() {
    if (!seq) return
    if (!playing) { replay(); return }
    if (seq.isPaused) { seq.resume(); setPaused(false) } else { seq.pause(); setPaused(true) }
  }
  function replay() { setCur(-1); playClips(lastClips.current) }
  function nextSpeed() {
    const up = SPEEDS.find((s) => s > settings.speed + 0.001)
    set({ speed: up ?? SPEEDS[0] })
  }

  // ---------------- documents and photos
  function openFile(f: File, camera = false) {
    setMenuOpen(false)
    setDragOver(false)
    if (isAudio(f)) { speech.sendFile(f); return }
    stopTyping()
    ra.close()
    const photo = isImage(f)
    setFile({ name: f.name, photo, camera, url: photo ? URL.createObjectURL(f) : undefined, raw: f, ocr: false })
    read(f, ocrLang)
  }

  /** read a file's text. Photos: Groq first, then (or with onDevice) the in-browser Tesseract reader. */
  async function read(f: File, lang: string, onDevice = false) {
    abortRef.current?.abort()
    const ac = new AbortController()
    abortRef.current = ac
    setMode('loading')
    setLoadMsg(`Reading ${f.name}…`)
    setNote('')
    let groqFailed = ''
    if (isImage(f) && !onDevice) {
      setLoadMsg('Reading the text in your photo…')
      try {
        const p = await readPhotoText(f, ac.signal)
        if (ac.signal.aborted) return
        const paragraphs = textParagraphs(p.english)
        if (!paragraphs.length) {
          closeDoc('No text found in that photo. Try a sharper photo, taken straight on, with good light.')
          return
        }
        setFile((x) => (x ? { ...x, ocr: true, via: 'groq' } : x))
        setCheckText(paragraphs.join('\n\n'))
        setOcrInfo(LANG_NOTE[p.language.toLowerCase()] ?? '')
        setMode('check')
        abortRef.current = null
        return
      } catch (e) {
        if (ac.signal.aborted) return
        groqFailed = (e as Error).message
        setLoadMsg('Reading on this device instead…')
      }
    }
    try {
      const d = await extractText(f, (m) => { if (!ac.signal.aborted) setLoadMsg(m.charAt(0).toUpperCase() + m.slice(1)) }, { ocrLang: lang, signal: ac.signal })
      if (ac.signal.aborted) return
      if (!d.paragraphs.length) {
        closeDoc(d.ocr ? 'No text found in that photo. Try a sharper photo, taken straight on, with good light.' : 'That document has no text to sign.')
        return
      }
      if (d.ocr) {
        setFile((x) => (x ? { ...x, ocr: true, via: 'device' } : x))
        setCheckText(d.paragraphs.join('\n\n'))
        setOcrInfo([
          groqFailed ? `Read on this device instead (${groqFailed}), so check it carefully.` : '',
          d.pages && d.pages > MAX_OCR_PAGES ? `Only the first ${MAX_OCR_PAGES} of ${d.pages} pages were read.` : '',
          d.ocrSkipped ? `${d.ocrSkipped} unreadable line${d.ocrSkipped > 1 ? 's' : ''} (pictures or drawings) left out.` : '',
        ].filter(Boolean).join(' '))
        setMode('check')
        return
      }
      autoStart.current = true
      ra.open(d.paragraphs)
      setMode('read')
    } catch (e) {
      if (!ac.signal.aborted) closeDoc((e as Error).message)
    } finally {
      if (abortRef.current === ac) abortRef.current = null
    }
  }

  function closeDoc(message = '') {
    abortRef.current?.abort()
    abortRef.current = null
    ra.close()
    setFile(null)
    setMode('type')
    setNote(message)
  }

  function signChecked() {
    const paragraphs = textParagraphs(checkText)
    if (!paragraphs.length) return
    autoStart.current = true
    ra.open(paragraphs)
    setMode('read')
  }

  function editText() {
    ra.stop()
    setCheckText(ra.paras?.join('\n\n') ?? '')
    setOcrInfo('')
    setMode('check')
  }

  function pickPhoto() { setMenuOpen(false); photoInput.current?.click() }
  function takePhoto() {
    setMenuOpen(false)
    if (preferNativeCamera()) cameraInput.current?.click()
    else setShowCamera(true)
  }

  const onPicked = (camera = false) => (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0]
    e.target.value = ''   // so the same file can be picked again
    if (f) openFile(f, camera)
  }

  // ---------------- what is shown
  const ready = !!seq && !!lib
  const busy = docMode ? ra.playing : playing
  const isPaused = docMode ? ra.paused : paused
  const shownClip = docMode ? ra.now : now
  // show the user's own word, not the dictionary entry's name; letters show the letter
  const curStep: SignStep | null = docMode
    ? (ra.plan && ra.step >= 0 ? ra.plan.steps[ra.step] ?? null : null)
    : (plan && cur >= 0 && cur < plan.steps.length ? plan.steps[cur] : null)
  const captionWord = curStep?.kind === 'word' ? curStep.text.toUpperCase() : shownClip ? (shownClip.english ?? shownClip.gloss).toUpperCase() : ''
  const speedLabel = `${+settings.speed.toFixed(2)}×`
  const stateLabel = status || loadError || (!lib ? 'Loading signs…' : (loading || ra.loading) ? 'Loading signs…'
    : (speech.state === 'sending' || translating) ? 'Translating…' : '')
  const nSent = ra.sentences.length
  const docProgress = nSent ? (ra.finished ? 1 : ra.cur / nSent) : 0

  // chips: typing = the planned steps; reading = the current sentence's signs (filler words left out)
  const chips: { label: string; title: string; kind: 'word' | 'spell'; state: '' | 'now' | 'done' }[] = docMode
    ? (ra.plan?.steps ?? []).flatMap((s, k) => s.kind === 'word' || (s.kind === 'spell' && s.letters.length)
      ? [{ label: s.kind === 'word' ? s.text.toUpperCase() : s.letters.map((l) => l.letter.toUpperCase()).join(' · '),
          title: s.kind === 'word' ? `${s.text} → ${(s.entry.english ?? s.gloss).toLowerCase()}` : `${s.text}, spelled letter by letter`,
          kind: s.kind, state: (k === ra.step ? 'now' : ra.step > k ? 'done' : '') as '' | 'now' | 'done' }] : [])
    : (plan?.steps ?? []).map((s, i) => ({
        label: s.kind === 'word' ? s.text.toUpperCase() : s.letters.map((l) => l.letter.toUpperCase()).join(' · '),
        title: s.kind === 'word' ? `${s.text} → ${(s.entry.english ?? s.gloss).toLowerCase()}` : `${s.text}, spelled letter by letter`,
        kind: s.kind, state: i === cur ? 'now' : i < cur ? 'done' : '' }))

  return (
    <div className="uv" onDragEnter={(e) => { if (e.dataTransfer.types.includes('Files')) setDragOver(true) }}>
      <input ref={docInput} type="file" hidden accept={DOC_ACCEPT} onChange={onPicked()} />
      <input ref={photoInput} type="file" hidden accept="image/*" onChange={onPicked()} />
      <input ref={cameraInput} type="file" hidden accept="image/*" capture="environment" onChange={onPicked(true)} />
      <input ref={audioInput} type="file" hidden accept="audio/*,video/webm,video/mp4" onChange={onPicked()} />
      {showCamera && <CameraCapture onPhoto={(f) => { setShowCamera(false); openFile(f, true) }} onClose={() => setShowCamera(false)}
                                    onFallback={() => { setShowCamera(false); cameraInput.current?.click() }} />}
      {dragOver && (
        <div className="uv-drop" onDragOver={(e) => e.preventDefault()} onDragLeave={() => setDragOver(false)}
             onDrop={(e) => { e.preventDefault(); setDragOver(false); const f = e.dataTransfer.files[0]; if (f) openFile(f) }}>
          <div className="uv-drop-box">
            <Icon name="upload" size={36} />
            <b>Drop a document, photo or voice note</b>
            <span>PDF, Word, text, a photo of text, or audio</span>
          </div>
        </div>
      )}

      <header className="uv-header">
        <div className="uv-brand">
          <span className="uv-logo"><Icon name="hand" stroke="#fff" size={18} /></span>
          <span className="uv-name">Rumooz</span>
          <span className="uv-sub">Text to sign</span>
        </div>
        <span className="uv-spacer" />
        <button className={`uv-icon${settingsOpen ? ' on' : ''}`} aria-label="Settings" aria-expanded={settingsOpen}
                onClick={() => setSettingsOpen(!settingsOpen)}><Icon name="sliders" /></button>
        <button className="uv-testing" onClick={onTesting} title="Open the testing area (all tools and options)">
          <Icon name="flask" size={18} /><span>Testing</span>
        </button>
      </header>

      <main className={`uv-main${docMode ? ' doc' : ''}`}>
        {docMode && file && (
          <div className="uv-docbar">
            <span className="uv-filechip" title={file.name}>
              <Icon name={file.photo ? 'image' : 'file'} size={18} />
              <span className="uv-filename">{file.name}</span>
              <button className="uv-chipx" aria-label="Close and go back to typing" onClick={() => closeDoc()}><Icon name="x" size={14} /></button>
            </span>
            {mode === 'read' && <button className="uv-link" onClick={editText}><Icon name="pencil" size={16} />Edit text</button>}
            {mode === 'check' && <span className="uv-muted uv-hide-sm">{file.ocr ? 'Step 1 of 2 · Check the text, then sign' : 'Edit the text, then sign'}</span>}
            <span className="uv-grow" />
            {mode === 'read' && nSent > 0 && <>
              <span className="uv-muted">Sentence {Math.min(ra.cur + 1, nSent)} of {nSent}</span>
              <div className="uv-docprogress" aria-hidden="true"><div style={{ width: `${docProgress * 100}%` }} /></div>
            </>}
          </div>
        )}

        <div className="uv-body">
          {docMode && (
            <section className="uv-doc" aria-label={mode === 'read' ? 'Document' : 'Text'}>
              {mode === 'loading' && (
                <div className="uv-loading">
                  <span className="uv-spinner" aria-hidden="true" />
                  <span aria-live="polite">{loadMsg}</span>
                  <button className="uv-secondary" onClick={() => closeDoc()}>Cancel</button>
                </div>
              )}

              {mode === 'check' && file && (
                <div className="uv-check">
                  <div className="uv-check-head">
                    {file.url
                      ? <img className="uv-thumb" src={file.url} alt="Your photo" />
                      : <span className="uv-thumb doc"><Icon name="file" size={32} /></span>}
                    <div className="uv-check-intro">
                      <h2>{file.ocr ? 'We read this from your photo' : 'Edit the text'}</h2>
                      <p>{file.ocr ? 'Fix anything that looks wrong, then sign it.' : 'Change anything you like, then sign it.'}
                        {ocrInfo && <> {ocrInfo}</>}</p>
                      {file.ocr && file.via === 'device' && file.photo && (
                        <button className="uv-link uv-reread" onClick={() => read(file.raw, ocrLang)}><Icon name="replay" size={16} />Read again online</button>
                      )}
                      {file.ocr && file.via === 'device' && (
                        <div className="uv-lang">
                          <span>Text in the photo</span>
                          <div className="uv-seg small">
                            {(['eng', 'eng+urd'] as const).map((l) => (
                              <button key={l} className={ocrLang === l ? 'on' : ''} aria-pressed={ocrLang === l}
                                      onClick={() => { if (l !== ocrLang) { setOcrLang(l); read(file.raw, l, true) } }}>
                                {l === 'eng' ? 'English' : 'English + Urdu'}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                  <label htmlFor="uv-check-text" className="uv-sr">Text to sign</label>
                  <textarea id="uv-check-text" className="uv-textarea" dir="auto" value={checkText} onChange={(e) => setCheckText(e.target.value)} />
                  <div className="uv-check-actions">
                    <button className="uv-primary" disabled={!ready || !checkText.trim()} onClick={signChecked}>
                      <Icon name="play" fill="#fff" stroke="none" size={16} /><span className="uv-keep">Sign this text</span>
                    </button>
                    {file.photo && (
                      <button className="uv-secondary" onClick={file.camera ? takePhoto : pickPhoto}>
                        <Icon name={file.camera ? 'camera' : 'image'} size={18} />{file.camera ? 'Retake photo' : 'Choose another photo'}
                      </button>
                    )}
                    <span className="uv-grow" />
                    <span className="uv-muted uv-hide-sm">{textParagraphs(checkText).length} paragraph{textParagraphs(checkText).length === 1 ? '' : 's'}</span>
                  </div>
                </div>
              )}

              {mode === 'read' && (
                <div className="uv-doctext" ref={docRef}>
                  {ra.paragraphs.map((ids, p) => (
                    <p key={p}>
                      {ids.map((sid) => {
                        const s = ra.sentences[sid]
                        const isCur = sid === ra.cur
                        const done = ra.finished || sid < ra.cur
                        return (
                          <span key={sid} data-s={sid} className={`uv-sent${isCur && !ra.finished ? ' cur' : ''}${done ? ' done' : ''}`}
                                onClick={() => ra.playFrom(sid)} title="Tap to sign from here">
                            {s.tokens.map((t, k) => {
                              const on = isCur && ra.active && s.aligned && t.w0 < ra.active[1] && t.w1 > ra.active[0]
                              return <span key={k}><span className={`uv-tok${on ? ' now' : ''}`}
                                onClick={(e) => { e.stopPropagation(); ra.playFrom(sid, k) }}>{t.text}</span>{t.space}</span>
                            })}{' '}
                          </span>
                        )
                      })}
                    </p>
                  ))}
                  <p className="uv-doc-hint"><Icon name="pointer" size={14} />Tap any sentence or word to sign from there</p>
                </div>
              )}
            </section>
          )}

          <div className="uv-stage">
            <div className="uv-canvas" ref={ref} />
            <div className="uv-progress" aria-hidden="true"><div ref={bar} /></div>

            {busy && settings.captions && shownClip && (
              <div className={`uv-caption${isDark(bg) ? ' dark' : ''}`} aria-live="polite">
                <span className="uv-caption-label">{isPaused ? 'Paused' : 'Now signing'}</span>
                <span className="uv-caption-word">{captionWord}</span>
                {shownClip.urdu && <span className="uv-caption-urdu" dir="rtl" lang="ur">{shownClip.urdu}</span>}
              </div>
            )}
            {!busy && (
              <div className={`uv-pill${isDark(bg) ? ' dark' : ''}`}>
                <span className={`uv-dot${stateLabel ? ' busy' : ''}`} />
                {stateLabel || (mode === 'check' ? 'Ready to sign' : `Ready · ${AVATARS[avatar].label}`)}
              </div>
            )}
            {speech.state === 'recording' && (
              <div className="uv-listening"><span className="uv-rec-dot" />Listening… I'll sign it when you stop</div>
            )}

            {(mode === 'read' || (!docMode && plan)) && (
              <div className={`uv-dock${mode === 'read' ? ' reading' : ''}`}>
                {busy && settings.captions && shownClip && (
                  <div className="uv-dock-caption" aria-hidden="true">
                    <b>{captionWord}</b>{shownClip.urdu && <span dir="rtl" lang="ur">{shownClip.urdu}</span>}
                  </div>
                )}
                <div className="uv-chips">
                  {chips.map((c, i) => <span key={i} className={`uv-chip ${c.kind}${c.state ? ` ${c.state}` : ''}`} title={c.title}>{c.label}</span>)}
                  {mode === 'read' && ra.plan && chips.length === 0 && <span className="uv-muted">Nothing to sign in this sentence</span>}
                </div>
                <div className="uv-controls">
                  {mode === 'read' ? <>
                    <button className="uv-icon" aria-label="Previous sentence" disabled={ra.cur === 0} onClick={() => ra.go(ra.cur - 1)}><Icon name="prev" fill="currentColor" size={18} /></button>
                    <button className="uv-icon dark round" aria-label={ra.playing && !ra.paused ? 'Pause' : 'Play'} disabled={!ready} onClick={ra.toggle}>
                      <Icon name={ra.playing && !ra.paused ? 'pause' : ra.finished ? 'replay' : 'play'} fill={ra.finished && !ra.playing ? 'none' : '#fff'} stroke={ra.finished && !ra.playing ? '#fff' : 'none'} size={18} />
                    </button>
                    <button className="uv-icon" aria-label="Next sentence" disabled={ra.cur >= nSent - 1} onClick={() => ra.go(ra.cur + 1)}><Icon name="next" fill="currentColor" size={18} /></button>
                  </> : <>
                    <button className="uv-icon" aria-label="Replay" onClick={replay} disabled={!lastClips.current.length}><Icon name="replay" /></button>
                    <button className="uv-icon dark" aria-label={playing && !paused ? 'Pause' : 'Play'} onClick={togglePause}>
                      <Icon name={playing && !paused ? 'pause' : 'play'} fill="#fff" stroke="none" size={18} />
                    </button>
                  </>}
                  <button className="uv-icon uv-speed" aria-label={`Signing speed ${speedLabel}`} onClick={nextSpeed}>{speedLabel}</button>
                </div>
              </div>
            )}
          </div>
        </div>

        {!docMode && (
          <div className="uv-composer-wrap">
            {menuOpen && (
              <>
                <div className="uv-scrim" onClick={() => setMenuOpen(false)} />
                <section className="uv-attach" aria-label="Attach">
                  <AttachItem icon="file" title="Document" sub="PDF, Word or text file" onClick={() => { setMenuOpen(false); docInput.current?.click() }} />
                  <AttachItem icon="image" title="Photo of text" sub="A notice, page or sign board" onClick={pickPhoto} />
                  <AttachItem icon="camera" title="Take a photo" sub="Point your camera at the text" onClick={takePhoto} />
                  <AttachItem icon="music" title="Voice note" sub="Audio in Urdu, English or both" onClick={() => { setMenuOpen(false); audioInput.current?.click() }} />
                </section>
              </>
            )}
            {speech.state === 'recording' ? (
              <div className="uv-composer rec">
                <span className="uv-timer">{fmt(speech.secs)}</span>
                <div className="uv-wave" aria-hidden="true">
                  {speech.levels.map((l, i) => <span key={i} style={{ height: `${4 + l * 32}px` }} />)}
                </div>
                <button className="uv-icon ghost" aria-label="Cancel recording" onClick={speech.cancel}><Icon name="x" /></button>
                <button className="uv-primary red" onClick={speech.stop}><Icon name="stop" fill="#fff" stroke="none" size={14} /><span>Stop and sign</span></button>
              </div>
            ) : (
              <div className="uv-composer">
                <button className={`uv-icon ghost${menuOpen ? ' on' : ''}`} aria-label="Attach a document, photo or voice note" aria-expanded={menuOpen}
                        disabled={speech.state !== 'idle'} onClick={() => setMenuOpen(!menuOpen)}><Icon name="clip" /></button>
                <label htmlFor="uv-text" className="uv-sr">Text to sign</label>
                <input id="uv-text" className="uv-input" type="text" dir="auto" value={text} autoComplete="off"
                       placeholder={speech.state === 'sending' ? 'Translating what you said…' : 'Type in English or Urdu…'}
                       onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && signTyped()} />
                <button className="uv-mic" aria-label="Speak" disabled={!ready || speech.state !== 'idle'} onClick={speech.start}>
                  <Icon name="mic" size={22} />
                </button>
                <button className="uv-primary" aria-label="Sign" disabled={!ready || !text.trim() || loading || translating} onClick={() => signTyped()}>
                  <Icon name="play" fill="#fff" stroke="none" size={16} /><span>Sign</span>
                </button>
              </div>
            )}
            <div className="uv-hint">
              {speech.error || note ? <span className="uv-warn">{speech.error || note}</span> : speech.state === 'recording' ? (
                <span>Speak Urdu, English or both · stops by itself after {MAX_SECONDS} seconds</span>
              ) : plan ? (
                <>
                  {asEnglish && <span className="uv-as" title="Groq turned what you typed into this English before signing">Signed as “{asEnglish}”</span>}
                  {groqWhy && <span className="uv-as muted">Signed as typed: {groqWhy}</span>}
                  <span className="uv-key"><span className="uv-swatch word" />Word sign</span>
                  <span className="uv-key"><span className="uv-swatch spell" />Spelled letter by letter</span>
                  <span className="uv-grow" />
                  <span>{settings.pslOrder ? 'Signed in PSL word order' : 'Signed in English word order'}</span>
                </>
              ) : (
                <>
                  <span>Try</span>
                  {EXAMPLES.map((ex) => (
                    <button key={ex} className="uv-example" disabled={!ready} onClick={() => { setText(ex); signText(ex) }}>{ex}</button>
                  ))}
                  <span className="uv-grow" />
                  <span className="uv-hide-sm">Speak Urdu, English or both</span>
                </>
              )}
            </div>
          </div>
        )}
        {docMode && (ra.error) && <p className="uv-warn uv-doc-error">{ra.error}</p>}
      </main>

      {settingsOpen && (
        <>
          <div className="uv-scrim" onClick={() => setSettingsOpen(false)} />
          <section className="uv-settings" aria-label="Settings">
            <div className="uv-settings-head">
              <h2>Settings</h2>
              <button className="uv-icon ghost small" aria-label="Close settings" onClick={() => setSettingsOpen(false)}><Icon name="x" size={18} /></button>
            </div>

            <Field label="Avatar">
              <div className="uv-two">
                {AVATAR_KEYS.map((k) => (
                  <button key={k} className={`uv-avatar${k === avatar ? ' on' : ''}`} aria-pressed={k === avatar} onClick={() => k !== avatar && onAvatar(k)}>
                    <span className={`uv-face ${k}`}>{AVATARS[k].label[0]}</span>{AVATARS[k].label}
                  </button>
                ))}
              </div>
            </Field>

            <Field label="Signing speed" value={speedName(settings.speed)} htmlFor="uv-sp">
              <input id="uv-sp" type="range" min={0.25} max={1.5} step={0.05} value={settings.speed} onChange={(e) => set({ speed: Number(e.target.value) })} />
              <div className="uv-range-ends"><span>Slower</span><span>Faster</span></div>
            </Field>

            <Field label="Spelling speed" value={speedName(settings.letterSpeed)} htmlFor="uv-lsp">
              <input id="uv-lsp" type="range" min={0.25} max={2} step={0.05} value={settings.letterSpeed} onChange={(e) => set({ letterSpeed: Number(e.target.value) })} />
            </Field>

            <Field label="Hands">
              <div className="uv-seg">
                <button className={settings.hands === 1 ? 'on' : ''} aria-pressed={settings.hands === 1} onClick={() => set({ hands: 1 })}>One hand</button>
                <button className={settings.hands === 2 ? 'on' : ''} aria-pressed={settings.hands === 2} onClick={() => set({ hands: 2 })}>Two hands</button>
              </div>
            </Field>

            <Field label="Avatar background" value={BACKGROUNDS.find((b) => b.hex === bg.toLowerCase())?.name ?? bg.toUpperCase()}>
              <div className="uv-swatches">
                {BACKGROUNDS.map((b) => (
                  <button key={b.hex} className={`uv-bg${b.hex === bg.toLowerCase() ? ' on' : ''}`} style={{ background: b.hex }}
                          aria-label={b.name} title={b.name} aria-pressed={b.hex === bg.toLowerCase()} onClick={() => set({ bg: b.hex })} />
                ))}
                <label className={`uv-bg custom${BACKGROUNDS.some((b) => b.hex === bg.toLowerCase()) ? '' : ' on'}`} title="Any colour">
                  <Icon name="plus" size={18} />
                  <input type="color" aria-label="Pick any background colour" value={bg} onChange={(e) => set({ bg: e.target.value })} />
                </label>
              </div>
            </Field>

            <label className="uv-toggle">
              <span><b>Translate typed text with Groq</b><small>Urdu, Roman Urdu and spelling are turned into simple English online before signing. Off: signed exactly as typed, and nothing is sent.</small></span>
              <input type="checkbox" checked={settings.groqText} onChange={(e) => set({ groqText: e.target.checked })} />
            </label>

            <label className="uv-toggle">
              <span><b>PSL word order</b><small>Time first, verb last, question word at the end. Off: signs follow the English order.</small></span>
              <input type="checkbox" checked={settings.pslOrder} onChange={(e) => set({ pslOrder: e.target.checked })} />
            </label>

            <label className="uv-toggle">
              <span><b>Show captions</b><small>Word being signed, in English and Urdu</small></span>
              <input type="checkbox" checked={settings.captions} onChange={(e) => set({ captions: e.target.checked })} />
            </label>
          </section>
        </>
      )}
    </div>
  )
}

function AttachItem({ icon, title, sub, onClick }: { icon: string; title: string; sub: string; onClick: () => void }) {
  return (
    <button className="uv-attach-item" onClick={onClick}>
      <span className="uv-attach-icon"><Icon name={icon} /></span>
      <span className="uv-attach-text"><b>{title}</b><small>{sub}</small></span>
    </button>
  )
}

function Field({ label, value, htmlFor, children }: { label: string; value?: string; htmlFor?: string; children: ReactNode }) {
  return (
    <div className="uv-field">
      <div className="uv-field-head">{htmlFor ? <label htmlFor={htmlFor}>{label}</label> : <span>{label}</span>}{value && <span className="uv-muted">{value}</span>}</div>
      {children}
    </div>
  )
}

const speedName = (s: number) => (Math.abs(s - 1) < 0.03 ? 'Normal' : `${+s.toFixed(2)}×`)
const fmt = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
function isDark(h: string) {
  const n = parseInt(h.slice(1), 16)
  return ((n >> 16) * 299 + ((n >> 8) & 255) * 587 + (n & 255) * 114) / 1000 < 128
}

const PATHS: Record<string, ReactNode> = {
  hand: <><path d="M18 11V6a2 2 0 0 0-4 0v5" /><path d="M14 10V4a2 2 0 0 0-4 0v6" /><path d="M10 10.5V6a2 2 0 0 0-4 0v8" /><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15" /></>,
  sliders: <><line x1="21" x2="14" y1="4" y2="4" /><line x1="10" x2="3" y1="4" y2="4" /><line x1="21" x2="12" y1="12" y2="12" /><line x1="8" x2="3" y1="12" y2="12" /><line x1="21" x2="16" y1="20" y2="20" /><line x1="12" x2="3" y1="20" y2="20" /><line x1="14" x2="14" y1="2" y2="6" /><line x1="8" x2="8" y1="10" y2="14" /><line x1="16" x2="16" y1="18" y2="22" /></>,
  flask: <><path d="M10 2v7.31" /><path d="M14 9.3V1.99" /><path d="M8.5 2h7" /><path d="M14 9.3a6.5 6.5 0 1 1-4 0" /><path d="M5.52 16h12.96" /></>,
  clip: <path d="m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l8.57-8.57A4 4 0 1 1 18 8.84l-8.59 8.57a2 2 0 0 1-2.83-2.83l8.49-8.48" />,
  mic: <><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" /><path d="M19 10v2a7 7 0 0 1-14 0v-2" /><line x1="12" x2="12" y1="19" y2="22" /></>,
  play: <polygon points="6 3 20 12 6 21 6 3" />,
  pause: <><rect x="6" y="4" width="4" height="16" rx="1" /><rect x="14" y="4" width="4" height="16" rx="1" /></>,
  stop: <rect x="3" y="3" width="18" height="18" rx="3" />,
  replay: <><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" /><path d="M3 3v5h5" /></>,
  prev: <><polygon points="19 20 9 12 19 4 19 20" /><line x1="5" x2="5" y1="19" y2="5" /></>,
  next: <><polygon points="5 4 15 12 5 20 5 4" /><line x1="19" x2="19" y1="5" y2="19" /></>,
  x: <><path d="M18 6 6 18" /><path d="m6 6 12 12" /></>,
  plus: <><path d="M12 5v14" /><path d="M5 12h14" /></>,
  file: <><path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z" /><path d="M14 2v4a2 2 0 0 0 2 2h4" /><path d="M16 13H8" /><path d="M16 17H8" /></>,
  image: <><rect width="18" height="18" x="3" y="3" rx="2" /><circle cx="9" cy="9" r="2" /><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21" /></>,
  camera: <><path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z" /><circle cx="12" cy="13" r="3" /></>,
  music: <><path d="M9 18V5l12-2v13" /><circle cx="6" cy="18" r="3" /><circle cx="18" cy="16" r="3" /></>,
  upload: <><path d="M12 13v8" /><path d="M4 14.9A7 7 0 1 1 15.7 8h1.8a4.5 4.5 0 0 1 2.5 8.2" /><path d="m8 17 4-4 4 4" /></>,
  pencil: <><path d="M12 20h9" /><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z" /></>,
  pointer: <><path d="m9 9 5 12 1.8-5.2L21 14Z" /><path d="M7.2 2.2 8 5.1" /><path d="m5.1 8-2.9-.8" /><path d="M14 4.1 12 6" /><path d="m6 12-1.9 2" /></>,
}

function Icon({ name, size = 20, stroke = 'currentColor', fill = 'none' }: { name: string; size?: number; stroke?: string; fill?: string }) {
  return (
    <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill={fill} stroke={stroke}
         strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">{PATHS[name]}</svg>
  )
}
