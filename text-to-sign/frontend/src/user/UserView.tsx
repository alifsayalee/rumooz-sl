import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Color } from 'three'
import { planFiles, planSigns, type Clip, type ClipIndex, type SignStep } from '../player'
import { useAvatarStage } from '../pages/useAvatarStage'
import { AVATARS, AVATAR_KEYS, clipLoaderFor, type AvatarKey } from '../avatars'
import synonyms from '../player/signSynonyms.json'
import { clipSource, loadHfadIndex, newHfadLoader, signLibrary } from '../signSources'
import { ACCEPT } from '../document/extractText'
import { useSpeech, MAX_SECONDS } from '../speech/useSpeech'
import './userView.css'

/**
 * Clean view for end users (the default page). Type, speak or attach -> the avatar signs.
 * Fixed choices, all of which can still be changed in the Testing area (App.tsx):
 * complete-sign clips (v4, the avatar's own folder when it has one), filler words left out,
 * PSL word order, HFAD signs filling psl.org.pk gaps.
 * Design: claude.ai Design canvas "Rumooz text-to-sign user view" (Dec 2026).
 */

const PIPELINE = 'v4'
const PIPELINE_URL = '/clips_v4'
const SPEEDS = [0.5, 0.75, 1, 1.25, 1.5]
const AUDIO_EXT = /\.(mp3|m4a|wav|ogg|oga|opus|webm|mp4|aac|flac)$/i
const EXAMPLES = ['Assalam o alaikum', 'Where is the hospital?', 'My name is Ali']

export const BACKGROUNDS = [
  { name: 'Light grey', hex: '#e9eef0' }, { name: 'White', hex: '#ffffff' }, { name: 'Soft green', hex: '#dcebe4' },
  { name: 'Sky', hex: '#dbe7f5' }, { name: 'Sand', hex: '#f1e6d6' }, { name: 'Charcoal', hex: '#1f2529' },
]

type Settings = { speed: number; letterSpeed: number; hands: 1 | 2; captions: boolean; bg: string | null }
const SETTINGS_KEY = 'psl-user-settings'
const DEFAULTS: Settings = { speed: 1, letterSpeed: 1, hands: 1, captions: true, bg: null }

function loadSettings(): Settings {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? '{}') } } catch { return DEFAULTS }
}
const hex = (n: number) => '#' + n.toString(16).padStart(6, '0')

type Shown = Extract<SignStep, { kind: 'word' | 'spell' }>
type Plan = { steps: Shown[]; stepOfClip: number[] }

type Props = {
  onAvatar: (k: AvatarKey) => void
  onTesting: () => void
  onDocument: (f: File) => void
  settingsOpen: boolean
  setSettingsOpen: (open: boolean) => void
}

export default function UserView({ onAvatar, onTesting, onDocument, settingsOpen, setSettingsOpen }: Props) {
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

  const [text, setText] = useState('')
  const [plan, setPlan] = useState<Plan | null>(null)
  const planRef = useRef<Plan | null>(null)
  const [cur, setCur] = useState(-1)          // step being signed
  const [now, setNow] = useState<Clip | null>(null)
  const [playing, setPlaying] = useState(false)
  const [paused, setPaused] = useState(false)
  const [loading, setLoading] = useState(false)
  const [note, setNote] = useState('')
  const lastClips = useRef<Clip[]>([])
  const bar = useRef<HTMLDivElement>(null)
  const fileInput = useRef<HTMLInputElement>(null)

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
  // progress + events
  useEffect(() => {
    if (!seq || !stage) return
    seq.onProgress = (i, clip) => { setNow(clip); setCur(planRef.current?.stepOfClip[i] ?? -1) }
    seq.onEnd = () => { setPlaying(false); setPaused(false); setCur(Infinity) }
    return stage.onFrame(() => { if (bar.current) bar.current.style.width = `${seq.progress * 100}%` })
  }, [seq, stage])
  // Esc closes settings
  useEffect(() => {
    if (!settingsOpen) return
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') setSettingsOpen(false) }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [settingsOpen, setSettingsOpen])

  async function playClips(clips: Clip[]) {
    if (!seq || !clips.length) return
    lastClips.current = clips
    seq.play(clips)
    setPlaying(true)
    setPaused(false)
  }

  async function signText(source = text) {
    if (!lib || !seq || !source.trim()) return
    setNote('')
    const all = planSigns(source, lib.index, lib.lookup, settings.hands, { dropFillers: true, pslOrder: true })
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

  function attach(f: File) {
    if (f.type.startsWith('audio/') || f.type.startsWith('video/') || AUDIO_EXT.test(f.name)) speech.sendFile(f)
    else onDocument(f)
  }

  const ready = !!seq && !!lib
  const stateLabel = status || loadError || (!lib ? 'Loading signs…' : loading ? 'Loading signs…' : speech.state === 'sending' ? 'Translating…' : '')
  // show the user's own word, not the dictionary entry's name (e.g. "not", not "NO/NOT/GREEN/…"); letters show the letter
  const curStep = plan && cur >= 0 && cur < plan.steps.length ? plan.steps[cur] : null
  const captionWord = curStep?.kind === 'word' ? curStep.text.toUpperCase() : now ? (now.english ?? now.gloss).toUpperCase() : ''
  const speedLabel = `${+settings.speed.toFixed(2)}×`

  return (
    <div className="uv">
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

      <main className="uv-main">
        <div className="uv-stage">
          <div className="uv-canvas" ref={ref} />
          <div className="uv-progress" aria-hidden="true"><div ref={bar} /></div>

          {playing && settings.captions && now && (
            <div className={`uv-caption${isDark(bg) ? ' dark' : ''}`} aria-live="polite">
              <span className="uv-caption-label">{paused ? 'Paused' : 'Now signing'}</span>
              <span className="uv-caption-word">{captionWord}</span>
              {now.urdu && <span className="uv-caption-urdu" dir="rtl" lang="ur">{now.urdu}</span>}
            </div>
          )}
          {!playing && (
            <div className={`uv-pill${isDark(bg) ? ' dark' : ''}`}>
              <span className={`uv-dot${stateLabel ? ' busy' : ''}`} />
              {stateLabel || `Ready · ${AVATARS[avatar].label}`}
            </div>
          )}
          {speech.state === 'recording' && (
            <div className="uv-listening"><span className="uv-rec-dot" />Listening… I'll sign it when you stop</div>
          )}

          {plan && (
            <div className="uv-dock">
              {playing && settings.captions && now && (
                <div className="uv-dock-caption" aria-hidden="true">
                  <b>{captionWord}</b>{now.urdu && <span dir="rtl" lang="ur">{now.urdu}</span>}
                </div>
              )}
              <div className="uv-chips">
                {plan.steps.map((s, i) => (
                  <span key={i} className={`uv-chip ${s.kind}${i === cur ? ' now' : i < cur ? ' done' : ''}`}
                        title={s.kind === 'word' ? `${s.text} → ${(s.entry.english ?? s.gloss).toLowerCase()}` : `${s.text}, spelled letter by letter`}>
                    {s.kind === 'word' ? s.text.toUpperCase() : s.letters.map((l) => l.letter.toUpperCase()).join(' · ')}
                  </span>
                ))}
              </div>
              <div className="uv-controls">
                <button className="uv-icon" aria-label="Replay" onClick={replay} disabled={!lastClips.current.length}><Icon name="replay" /></button>
                <button className="uv-icon dark" aria-label={playing && !paused ? 'Pause' : 'Play'} onClick={togglePause}>
                  <Icon name={playing && !paused ? 'pause' : 'play'} fill="#fff" stroke="none" size={18} />
                </button>
                <button className="uv-icon uv-speed" aria-label={`Signing speed ${speedLabel}`} onClick={nextSpeed}>{speedLabel}</button>
              </div>
            </div>
          )}
        </div>

        <div className="uv-composer-wrap">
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
              <button className="uv-icon ghost" aria-label="Attach a document or audio file" disabled={speech.state !== 'idle'}
                      onClick={() => fileInput.current?.click()}><Icon name="clip" /></button>
              <input ref={fileInput} type="file" hidden accept={`${ACCEPT},audio/*,video/webm,video/mp4`}
                     onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) attach(f) }} />
              <label htmlFor="uv-text" className="uv-sr">Text to sign</label>
              <input id="uv-text" className="uv-input" type="text" dir="auto" value={text} autoComplete="off"
                     placeholder={speech.state === 'sending' ? 'Translating what you said…' : 'Type in English or Urdu…'}
                     onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && signText()} />
              <button className="uv-mic" aria-label="Speak" disabled={!ready || speech.state !== 'idle'} onClick={speech.start}>
                <Icon name="mic" size={22} />
              </button>
              <button className="uv-primary" aria-label="Sign" disabled={!ready || !text.trim() || loading} onClick={() => signText()}>
                <Icon name="play" fill="#fff" stroke="none" size={16} /><span>Sign</span>
              </button>
            </div>
          )}
          <div className="uv-hint">
            {speech.error || note ? <span className="uv-warn">{speech.error || note}</span> : speech.state === 'recording' ? (
              <span>Speak Urdu, English or both · stops by itself after {MAX_SECONDS} seconds</span>
            ) : plan ? (
              <>
                <span className="uv-key"><span className="uv-swatch word" />Word sign</span>
                <span className="uv-key"><span className="uv-swatch spell" />Spelled letter by letter</span>
                <span className="uv-grow" />
                <span>Signed in PSL word order</span>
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
              <span><b>Show captions</b><small>Word being signed, in English and Urdu</small></span>
              <input type="checkbox" checked={settings.captions} onChange={(e) => set({ captions: e.target.checked })} />
            </label>
          </section>
        </>
      )}
    </div>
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
  x: <><path d="M18 6 6 18" /><path d="m6 6 12 12" /></>,
  plus: <><path d="M12 5v14" /><path d="M5 12h14" /></>,
}

function Icon({ name, size = 20, stroke = 'currentColor', fill = 'none' }: { name: string; size?: number; stroke?: string; fill?: string }) {
  return (
    <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill={fill} stroke={stroke}
         strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">{PATHS[name]}</svg>
  )
}
