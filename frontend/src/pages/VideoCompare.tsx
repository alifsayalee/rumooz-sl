import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { ClipLoader, idlePose, sampleClip, type Clip as BaseClip, type ClipIndex, type ClipIndexEntry } from '../player'
import { useAvatarStage } from './useAvatarStage'
import { clipLoaderFor, type AvatarKey } from '../avatars'
import './videoCompare.css'

/**
 * "Video vs avatar": the source dictionary video on the left, the avatar on the right, driven by the
 * same clock. Pick a word and which processed clips to play (v1 / v3 / v4). The timeline shows the
 * whole video and which part of it each version keeps.
 * URL: ?page=compare&word=<gloss>&version=v4
 */

type Clip = BaseClip & {
  source_range_s?: [number, number]
  repetitions_s?: [number, number][]
  flags?: string[]
  pipeline?: string
}

const VERSIONS = {
  v1: { label: 'Original (v1)', url: '/clips' },
  v3: { label: 'Improved (v3)', url: '/clips_v3' },
  v4: { label: 'Complete signs (v4)', url: '/clips_v4' },
} as const
type VersionKey = keyof typeof VERSIONS
const VERSION_KEYS = Object.keys(VERSIONS) as VersionKey[]
/** one clip loader per version, for the avatar picked in the header (its own clips where they exist) */
const loadersFor = (avatar: AvatarKey) =>
  Object.fromEntries(VERSION_KEYS.map((k) => [k, clipLoaderFor(avatar, k, VERSIONS[k].url)])) as Record<VersionKey, ClipLoader>
const STEP = 1 / 30

function pickVariant(entries: ClipIndexEntry[] | undefined, variant: number) {
  return entries ? entries.find((e) => (e.variant ?? 1) === variant) ?? entries[0] : undefined
}

export default function VideoCompare() {
  const { ref, seq, status, avatar } = useAvatarStage()
  const loaders = useMemo(() => loadersFor(avatar), [avatar])
  const query = useMemo(() => new URLSearchParams(location.search), [])
  const [version, setVersion] = useState<VersionKey>(() => {
    const v = query.get('version')
    return v && v in VERSIONS ? (v as VersionKey) : 'v4'
  })
  const [indexes, setIndexes] = useState<Partial<Record<VersionKey, ClipIndex | null>>>({})
  const [gloss, setGloss] = useState(query.get('word') ?? '')
  const [variant, setVariant] = useState(1)
  const [filter, setFilter] = useState('')
  const [clip, setClip] = useState<Clip | null>(null)
  const [windows, setWindows] = useState<Partial<Record<VersionKey, [number, number]>>>({})
  const [clipError, setClipError] = useState('')
  const [videoError, setVideoError] = useState('')
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [range, setRange] = useState<'sign' | 'full'>('sign')
  const [duration, setDuration] = useState(0)

  const videoRef = useRef<HTMLVideoElement>(null)
  const cursorRef = useRef<HTMLDivElement>(null)
  const timeRef = useRef<HTMLSpanElement>(null)
  const live = useRef({ clip: null as Clip | null, range: 'sign' as 'sign' | 'full', win: [0, 0] as [number, number], seq })
  live.current.seq = seq

  // ---- indexes of all versions (missing ones are shown as unavailable)
  useEffect(() => {
    for (const k of VERSION_KEYS) {
      loaders[k].index()
        .then((ix) => setIndexes((p) => ({ ...p, [k]: ix })))
        .catch(() => setIndexes((p) => ({ ...p, [k]: null })))
    }
  }, [])

  const words = useMemo(() => {
    const m = new Map<string, string>()
    for (const k of VERSION_KEYS) {
      for (const [g, entries] of Object.entries(indexes[k] ?? {})) if (!m.has(g)) m.set(g, entries[0]?.english ?? g)
    }
    return [...m.entries()].map(([g, label]) => ({ gloss: g, label })).sort((a, b) => a.label.localeCompare(b.label))
  }, [indexes])
  useEffect(() => { if (!gloss && words.length) setGloss(words[0].gloss) }, [words, gloss])

  const entries = indexes[version]?.[gloss]
  const entry = pickVariant(entries, variant)
  const anyEntries = entries ?? VERSION_KEYS.map((k) => indexes[k]?.[gloss]).find(Boolean)
  const variants = [...new Set((anyEntries ?? []).map((e) => e.variant ?? 1))].sort()
  const videoFile = (entry ?? pickVariant(anyEntries, variant))?.file
  const videoSrc = videoFile ? `/videos/${videoFile.replace(/\.json$/, '.mp4')}` : ''

  // ---- the clip of the chosen version
  useEffect(() => {
    setClip(null)
    setClipError('')
    if (!gloss) return
    const ix = indexes[version]
    if (ix === undefined) return
    if (ix === null) { setClipError(`No ${version} clips found - build them first`); return }
    if (!entry) { setClipError(`"${gloss}" has no ${version} clip`); return }
    let cancelled = false
    loaders[version].clip(entry.file)
      .then((c) => { if (!cancelled) setClip(c as Clip) })
      .catch((e) => { if (!cancelled) setClipError(e.message) })
    return () => { cancelled = true }
  }, [version, gloss, entry?.file, indexes])

  // ---- which part of the video each version keeps (for the timeline)
  useEffect(() => {
    setWindows({})
    let cancelled = false
    for (const k of VERSION_KEYS) {
      const e = pickVariant(indexes[k]?.[gloss], variant)
      if (!e) continue
      loaders[k].clip(e.file).then((c) => {
        const r = (c as Clip).source_range_s
        if (!cancelled && r) setWindows((p) => ({ ...p, [k]: r }))
      }).catch(() => {})
    }
    return () => { cancelled = true }
  }, [gloss, variant, indexes])

  // ---- keep the animation loop's view of the state current
  const win: [number, number] = clip?.source_range_s ?? [0, duration || 0]
  live.current.clip = clip
  live.current.range = range
  live.current.win = win

  // when the clip changes: jump to its start; no clip: idle pose
  useEffect(() => {
    const v = videoRef.current
    if (!clip) { seq?.show(idlePose()); return }
    if (v && range === 'sign') v.currentTime = clip.source_range_s?.[0] ?? 0
  }, [clip, seq]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { if (videoRef.current) videoRef.current.playbackRate = speed }, [speed])
  useEffect(() => { setVideoError(''); setPlaying(false) }, [videoSrc])

  // ---- one clock: the video's time drives the avatar
  useEffect(() => {
    let raf = 0
    const tick = () => {
      raf = requestAnimationFrame(tick)
      const v = videoRef.current
      if (!v) return
      const { clip: c, range: r, win: [a, b], seq: sq } = live.current
      if (!v.paused && r === 'sign' && c && (v.currentTime >= b || v.currentTime < a - 0.1)) v.currentTime = a
      if (c && sq) sq.show(sampleClip(c, (v.currentTime - (c.source_range_s?.[0] ?? 0)) * c.fps))
      const d = v.duration || 1
      if (cursorRef.current) cursorRef.current.style.left = `${(100 * v.currentTime) / d}%`
      if (timeRef.current) timeRef.current.textContent = `${v.currentTime.toFixed(2)} s`
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [])

  function togglePlay() {
    const v = videoRef.current
    if (!v) return
    if (v.paused) {
      if (range === 'sign' && clip && (v.currentTime < win[0] || v.currentTime >= win[1] - 0.02)) v.currentTime = win[0]
      v.playbackRate = speed
      v.play().then(() => setPlaying(true)).catch(() => {})
    } else {
      v.pause()
      setPlaying(false)
    }
  }
  function step(dt: number) {
    const v = videoRef.current
    if (!v) return
    v.pause()
    setPlaying(false)
    v.currentTime = Math.min(Math.max(0, v.currentTime + dt), v.duration || 0)
  }
  function restart() {
    const v = videoRef.current
    if (v) v.currentTime = range === 'sign' && clip ? win[0] : 0
  }
  function seekTimeline(e: React.MouseEvent<HTMLDivElement>) {
    const v = videoRef.current
    if (!v || !v.duration) return
    const r = e.currentTarget.getBoundingClientRect()
    v.currentTime = ((e.clientX - r.left) / r.width) * v.duration
  }

  // keyboard: space play/pause, arrows step a frame (not while typing in the search box)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === 'INPUT') return
      if (e.code === 'Space') { e.preventDefault(); togglePlay() }
      else if (e.key === 'ArrowLeft') step(-STEP)
      else if (e.key === 'ArrowRight') step(STEP)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const pct = (x: number) => `${(100 * x) / (duration || 1)}%`
  const shown = filter
    ? words.filter((w) => w.label.toLowerCase().includes(filter.toLowerCase()) || w.gloss.includes(filter.toLowerCase()))
    : words

  return (
    <div className="vc">
      <div className="vc-stage">
        <div className="vc-pane vc-video">
          {videoSrc && (
            <video ref={videoRef} src={videoSrc} muted playsInline preload="auto"
                   onLoadedMetadata={(e) => {
                     setDuration(e.currentTarget.duration)
                     if (clip?.source_range_s && range === 'sign') e.currentTarget.currentTime = clip.source_range_s[0]
                   }}
                   onPause={() => setPlaying(false)} onPlay={() => setPlaying(true)}
                   onError={() => setVideoError(`Source video not found: data/raw/psl_dictionary/videos/${videoFile?.replace(/\.json$/, '.mp4')}`)} />
          )}
          <span className="vc-label">Source video</span>
          {videoError && <div className="vc-msg">{videoError}</div>}
        </div>
        <div className="vc-pane vc-avatar">
          <div className="canvas-host" ref={ref} />
          <span className="vc-label">Avatar - {VERSIONS[version].label}</span>
          {(status || clipError) && <div className="vc-msg">{status || clipError}</div>}
        </div>

        <div className="vc-bar">
          <div className="row">
            <button onClick={restart} title="back to the start">|◀</button>
            <button onClick={() => step(-STEP)} title="one frame back (←)">◀</button>
            <button className="primary" onClick={togglePlay} disabled={!videoSrc}>{playing ? 'Pause' : 'Play'}</button>
            <button onClick={() => step(STEP)} title="one frame forward (→)">▶</button>
            <label className="muted">speed{' '}
              <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
                {[0.25, 0.5, 0.75, 1].map((s) => <option key={s} value={s}>{s}×</option>)}
              </select>
            </label>
            <label className="muted"><input type="radio" checked={range === 'sign'} onChange={() => setRange('sign')} /> loop the clip only</label>
            <label className="muted"><input type="radio" checked={range === 'full'} onChange={() => setRange('full')} /> whole video</label>
            <span ref={timeRef} className="muted vc-time" />
          </div>
          <div className="vc-timeline" onMouseDown={seekTimeline} title="click to jump">
            <div className="vc-track">
              <span className="vc-track-label">video</span>
              {clip?.repetitions_s?.map(([a, b], i) => (
                <div key={i} className="vc-rep" style={{ left: pct(a), width: pct(b - a) }} title={`repetition ${i + 1}: ${a}-${b} s`} />
              ))}
            </div>
            {VERSION_KEYS.map((k) => (
              <div key={k} className={`vc-track${k === version ? ' current' : ''}`}>
                <span className="vc-track-label">{k} keeps</span>
                {windows[k] && <div className="vc-win" style={{ left: pct(windows[k]![0]), width: pct(windows[k]![1] - windows[k]![0]) }}
                                    title={`${k}: ${windows[k]![0]}-${windows[k]![1]} s`} />}
              </div>
            ))}
            <div ref={cursorRef} className="vc-cursor" />
          </div>
        </div>
      </div>

      <div className="panel">
        <section>
          <h3>Version</h3>
          {VERSION_KEYS.map((k) => (
            <label key={k} className="vc-choice">
              <input type="radio" name="vc-version" checked={version === k} onChange={() => setVersion(k)} />{' '}
              {VERSIONS[k].label}{indexes[k] === null && <span className="bad"> (not built)</span>}
            </label>
          ))}
          <p className="muted">Space = play / pause, ← → = one frame. The video and the avatar share one clock.</p>
        </section>
        {variants.length > 1 && (
          <section>
            <h3>Sign variant</h3>
            <div className="row">
              {variants.map((v) => (
                <label key={v}><input type="radio" checked={variant === v} onChange={() => setVariant(v)} /> variant {v}</label>
              ))}
            </div>
          </section>
        )}
        <section>
          <h3>Clip</h3>
          {clip ? (
            <div className="vc-info">
              <div><b>{clip.english ?? clip.gloss}</b> {clip.urdu && <span dir="rtl">{clip.urdu}</span>}</div>
              <div className="muted">length {(clip.frames / clip.fps).toFixed(1)} s, from {clip.source_range_s?.[0]}-{clip.source_range_s?.[1]} s of the video</div>
              {clip.repetitions_s && <div className="muted">repetitions found: {clip.repetitions_s.map(([a, b]) => `${a}-${b} s`).join(', ')}</div>}
              {clip.quality && <div className="muted">hand tracked in {Math.round(clip.quality.hand_coverage * 100)}% of frames</div>}
              {clip.flags?.map((f, i) => <div key={i} className="warn">{f}</div>)}
            </div>
          ) : <p className="muted">{clipError || 'loading…'}</p>}
        </section>
        <section>
          <h3>Word ({shown.length}{filter ? ` of ${words.length}` : ''})</h3>
          <input type="text" value={filter} placeholder="search, e.g. sculpt" onChange={(e) => setFilter(e.target.value)} />
          <WordList words={shown} selected={gloss} onPick={(g) => { setGloss(g); setVariant(1) }} />
        </section>
      </div>
    </div>
  )
}

/** The word buttons (memoised so the 800 buttons do not re-render while the video plays). */
const WordList = memo(function WordList({ words, selected, onPick }: {
  words: { gloss: string; label: string }[]; selected: string; onPick: (g: string) => void
}) {
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => { box.current?.querySelector('button.active')?.scrollIntoView({ block: 'nearest' }) }, [selected, words])
  return (
    <div className="grid vc-words" ref={box}>
      {words.map((w) => (
        <button key={w.gloss} className={w.gloss === selected ? 'active' : ''} onClick={() => onPick(w.gloss)}>{w.label}</button>
      ))}
    </div>
  )
})
