import type { VRM } from '@pixiv/three-vrm'
import type { Clip, Pose } from './types'
import { applyPose, blendPoses, idlePose, sampleClip } from './pose'

export interface SequencerOptions {
  /** seconds of cross-fade between two signs */
  blend?: number
  /** playback speed multiplier (word signs) */
  speed?: number
  /** playback speed for fingerspelled letters (alphabet clips); defaults to `speed` */
  letterSpeed?: number
  /** seconds of approach kept before a sign's active part when it follows another sign */
  lead?: number
  /** seconds kept after a sign's active part when another sign follows */
  tail?: number
}

interface Item {
  clip: Clip; inF: number; outF: number
  dur: number       // seconds of the clip that are played (clip time)
  letter: boolean   // alphabet clip -> plays at letterSpeed
  rate: number      // playback speed of this item
  start: number     // when it starts, in real seconds since play()
  wall: number      // how long it lasts, in real seconds (dur / rate)
  fade: number      // real seconds of cross-fade into this item
}

/** letters are the "English Alphabet" category, same rule as buildLookup() in textToSigns.ts */
const isLetterClip = (c: Clip) => /alphabet/i.test(c.category ?? '')

/**
 * Plays a list of clips one after another with smooth cross-fades.
 * Between consecutive signs the "back to rest" part is skipped, so fingerspelling
 * flows like a real signer instead of dropping the hands after every letter.
 */
export class Sequencer {
  private items: Item[] = []
  private t = 0
  private playing = false
  private paused = false
  private from: Pose = idlePose()       // pose shown when playback started (for the first cross-fade)
  private current: Pose = idlePose()
  private driven = new Set<string>(Object.keys(idlePose().bones))
  onEnd?: () => void
  onProgress?: (index: number, clip: Clip) => void
  private lastIndex = -1

  constructor(private vrm: VRM, private opts: SequencerOptions = {}) {
    applyPose(vrm, this.current, this.driven)
  }

  /** word-sign speed; can change while playing */
  set speed(v: number) { this.opts.speed = v; this.layout() }
  /** fingerspelling (letter) speed; can change while playing */
  set letterSpeed(v: number) { this.opts.letterSpeed = v; this.layout() }

  private rateOf(it: Item) {
    const s = this.opts.speed ?? 1
    return Math.max(it.letter ? (this.opts.letterSpeed ?? s) : s, 0.01)
  }

  private indexAt(t: number) { return this.items.findIndex((it) => t < it.start + it.wall) }

  /**
   * Turns clip times into a real-time schedule using each item's own speed (words vs letters).
   * Called on play() and whenever a speed changes; keeps the avatar at the same spot in the current sign.
   * With one speed for everything this gives exactly the old timing (all times divided by the speed).
   */
  private layout() {
    if (!this.items.length) return
    const blend = this.opts.blend ?? 0.2
    let cur = this.playing ? this.indexAt(this.t) : -1
    if (this.playing && cur === -1) cur = this.items.length - 1
    const into = cur >= 0 ? (this.t - this.items[cur].start) * this.items[cur].rate : 0   // clip seconds into it
    let start = 0
    for (const it of this.items) {
      it.rate = this.rateOf(it)
      it.start = start
      it.wall = it.dur / it.rate
      it.fade = blend / it.rate
      start += Math.max(it.dur - blend, 0.05) / it.rate
    }
    if (cur >= 0) this.t = this.items[cur].start + into / this.items[cur].rate
  }

  play(clips: Clip[]) {
    const lead = this.opts.lead ?? 0.25
    const tail = this.opts.tail ?? 0.1
    this.items = []
    clips.forEach((clip, i) => {
      const first = i === 0
      const last = i === clips.length - 1
      const inF = first ? 0 : Math.max(0, clip.active[0] - lead * clip.fps)
      const outF = last ? clip.frames - 1 : Math.min(clip.frames - 1, clip.active[1] + tail * clip.fps)
      const dur = (outF - inF) / clip.fps
      this.items.push({ clip, inF, outF, dur, letter: isLetterClip(clip), rate: 1, start: 0, wall: dur, fade: 0 })
      for (const b of Object.keys(clip.tracks)) this.driven.add(b)
    })
    this.playing = false   // so layout() starts from the beginning
    this.layout()
    this.from = this.current
    this.t = 0
    this.lastIndex = -1
    this.paused = false
    this.playing = this.items.length > 0
  }

  stop() { this.playing = false; this.paused = false }
  get isPlaying() { return this.playing }

  /** hold the avatar where it is; resume() carries on from the same spot */
  pause() { if (this.playing) this.paused = true }
  resume() { this.paused = false }
  get isPaused() { return this.paused }

  /** 0..1 through the current play() list (1 when nothing is playing) */
  get progress() {
    if (!this.playing || !this.items.length) return this.items.length ? 1 : 0
    const last = this.items[this.items.length - 1]
    return Math.min(this.t / (last.start + last.wall), 1)
  }

  /** advance time and pose the avatar; call once per rendered frame */
  update(dt: number) {
    if (!this.playing || this.paused) return
    this.t += dt   // real seconds; each item converts with its own rate

    const at = (it: Item) => sampleClip(it.clip, it.inF + Math.min((this.t - it.start) * it.rate, it.dur) * it.clip.fps)
    let i = this.indexAt(this.t)
    const finished = i === -1
    if (finished) i = this.items.length - 1
    let pose = at(this.items[i])
    // cross-fade from the previous sign while this one starts
    if (i > 0 && this.t - this.items[i].start < this.items[i].fade) {
      const w = smooth((this.t - this.items[i].start) / this.items[i].fade)
      pose = blendPoses(at(this.items[i - 1]), pose, w)
    }
    // cross-fade from whatever was shown before play() was called
    const f0 = this.items[0].fade
    if (this.t < f0) pose = blendPoses(this.from, pose, smooth(this.t / f0))

    if (i !== this.lastIndex) { this.lastIndex = i; this.onProgress?.(i, this.items[i].clip) }
    this.current = pose
    applyPose(this.vrm, pose, this.driven)
    if (finished) { this.playing = false; this.onEnd?.() }
  }

  /** show a fixed pose (used by the avatar test page) */
  show(pose: Pose) {
    for (const b of Object.keys(pose.bones)) this.driven.add(b)
    this.playing = false
    this.current = pose
    applyPose(this.vrm, pose, this.driven)
  }
}

function smooth(x: number) {
  const c = Math.min(Math.max(x, 0), 1)
  return c * c * (3 - 2 * c)
}
