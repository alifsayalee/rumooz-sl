/**
 * EXPERIMENT (v2): source video | original clip | v2 clip, all driven by the same source-video time.
 *   http://localhost:5173/compare_v2.html?clip=3-airport/179-emergency-landing.json
 *   optional: &v2=_ownrep  &t=7.2 (show one moment, seconds in the source video)  &novideo=1
 * Uses the existing player files unchanged. Delete this file and compare_v2.html to remove the page.
 */
import { Stage, loadAvatar, applyPose, sampleClip, REQUIRED_BONES, type Clip as BaseClip } from './player'
import type { VRM } from '@pixiv/three-vrm'

/** clip fields written by the backend that the shared player types do not list */
type Clip = BaseClip & { source_range_s?: [number, number]; source_video?: string | null }

const q = new URLSearchParams(location.search)
const clipPath = q.get('clip') ?? '3-airport/179-emergency-landing.json'
const base = clipPath.replace(/\.json$/, '')
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const video = $<HTMLVideoElement>('video')
const status = $('status')
const variantSel = $<HTMLSelectElement>('variant')
variantSel.value = q.get('v2') ?? ''

async function getClip(file: string): Promise<Clip> {
  const r = await fetch(`/clips/_v2/${file}`, { cache: 'no-cache' })
  if (!r.ok) throw new Error(`${file}: HTTP ${r.status} - run backend/tools/try_v2.py first`)
  return r.json()
}

const stages: Stage[] = []
const VIEWS: Record<string, [number, number, number]> = {
  front: [0, 1.3, 2.5], side: [2.3, 1.25, 0.7], side2: [-2.3, 1.25, 0.7], top: [0, 3.0, 0.9],
}
function setView(name: string) {
  const p = VIEWS[name] ?? VIEWS.front
  for (const st of stages) {
    st.camera.position.set(...p)
    st.controls.target.set(0, name === 'top' ? 1.1 : 1.15, name === 'front' ? 0 : 0.2)
    st.controls.update()
  }
}

async function makeAvatar(host: HTMLElement): Promise<VRM> {
  const stage = new Stage(host)
  stages.push(stage)
  const vrm = await loadAvatar('/avatar/jensen1.vrm')
  stage.setAvatar(vrm)
  return vrm
}

/** source-video seconds -> pose of a clip at that moment */
function show(vrm: VRM, clip: Clip, tSrc: number) {
  const f = (tSrc - (clip.source_range_s?.[0] ?? 0)) * clip.fps
  applyPose(vrm, sampleClip(clip, f), REQUIRED_BONES)
}

async function main() {
  status.textContent = 'loading…'
  const [orig, vrmA, vrmB] = await Promise.all([getClip(`${base}_original.json`), makeAvatar($('orig')), makeAvatar($('v2'))])
  let v2 = await getClip(`${base}${variantSel.value}.json`)
  const range = () => {
    const a = Math.min(orig.source_range_s![0], v2.source_range_s![0])
    const b = Math.max(orig.source_range_s![1], v2.source_range_s![1])
    return variantSel.value ? [v2.source_range_s![0], v2.source_range_s![1]] : [a, b]
  }
  let [t0, t1] = range()
  let t = t0
  let playing = false
  let speed = 1
  status.textContent = ''

  // source video: the local copy first (served by vite.compare.config.ts), then the online link
  const useVideo = !q.get('novideo')
  const videoNote = $('videonote')
  const sources = [`/videos/${base}.mp4`, ...(orig.source_video ? [orig.source_video] : [])]
  let srcIndex = 0
  const tryNextSource = () => {
    if (srcIndex >= sources.length) {
      videoNote.textContent = 'Source video: not available (start the page with run-compare.bat to use the local videos)'
      return
    }
    const src = sources[srcIndex++]
    videoNote.textContent = src.startsWith('/videos/') ? 'Source video (local file)' : 'Source video (online)'
    video.src = src
    video.load()
  }
  video.onerror = () => tryNextSource()
  video.onloadeddata = () => { if (Math.abs(video.currentTime - t) > 0.05) video.currentTime = t }
  if (useVideo) tryNextSource()

  const draw = () => {
    show(vrmA, orig, t)
    show(vrmB, v2, t)
    $<HTMLInputElement>('scrub').value = String(Math.round(((t - t0) / (t1 - t0)) * 1000))
    $('time').textContent = `${t.toFixed(2)} s`
  }
  const seekVideo = () => { if (useVideo && Math.abs(video.currentTime - t) > 0.05) video.currentTime = t }

  let last = performance.now()
  const tick = (now: number) => {
    const dt = Math.min((now - last) / 1000, 0.1)
    last = now
    if (playing) {
      if (useVideo && !video.paused && video.readyState >= 2) t = video.currentTime
      else t += dt * speed
      if (t > t1) { t = t0; seekVideo() }
      draw()
    }
    requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)

  $('play').onclick = () => {
    playing = !playing
    $('play').textContent = playing ? 'Pause' : 'Play'
    if (useVideo) { if (playing) { seekVideo(); video.playbackRate = speed; video.play().catch(() => {}) } else video.pause() }
  }
  $<HTMLSelectElement>('speed').onchange = (e) => { speed = Number((e.target as HTMLSelectElement).value); video.playbackRate = speed }
  $<HTMLInputElement>('scrub').oninput = (e) => {
    t = t0 + (Number((e.target as HTMLInputElement).value) / 1000) * (t1 - t0)
    seekVideo(); draw()
  }
  const setLabel = () => { $('v2label').textContent = variantSel.value === '_v3' ? 'v3 (v2 + hand contact)' : 'v2 (fixes 1, 3, 4, 5)' }
  setLabel()
  variantSel.onchange = async () => {
    setLabel(); v2 = await getClip(`${base}${variantSel.value}.json`); [t0, t1] = range(); t = t0; seekVideo(); draw() }

  // view (camera) and video picker (videos processed by backend/tools/batch_v3.py)
  const viewSel = $<HTMLSelectElement>('view')
  viewSel.value = q.get('view') ?? 'front'
  setView(viewSel.value)
  viewSel.onchange = () => setView(viewSel.value)
  const videoSel = $<HTMLSelectElement>('videopick')
  fetch('/clips/_v2/batch_summary.json', { cache: 'no-cache' }).then((r) => (r.ok ? r.json() : [])).then((rows: any[]) => {
    for (const r of rows) {
      const o = document.createElement('option')
      o.value = r.file
      o.textContent = `${r.english} (${r.group}) - overlap ${r.overlap_cm[0]}->${r.overlap_cm[2]} cm, glitch ${r.glitch_pct[0]}->${r.glitch_pct[2]}%`
      if (r.file === clipPath) o.selected = true
      videoSel.appendChild(o)
    }
  }).catch(() => {})
  videoSel.onchange = () => {
    if (!videoSel.value) return
    const u = new URL(location.href)
    u.searchParams.set('clip', videoSel.value)
    u.searchParams.set('v2', variantSel.value)
    u.searchParams.set('view', viewSel.value)
    u.searchParams.delete('t')
    location.href = u.toString()
  }

  if (q.get('t')) t = Number(q.get('t'))
  seekVideo()
  draw()
  ;(window as any).__cmp = { setT: (x: number) => { t = x; draw() }, setView, ready: true }
}

main().catch((e) => { status.textContent = String(e.message ?? e) })
