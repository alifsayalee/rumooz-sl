import type { VRM } from '@pixiv/three-vrm'
import type { Clip, Pose } from './types'
import { applyPose, blendPoses, idlePose, sampleClip } from './pose'

export interface SequencerOptions {
  /** seconds of cross-fade between two signs */
  blend?: number
  /** playback speed multiplier */
  speed?: number
  /** seconds of approach kept before a sign's active part when it follows another sign */
  lead?: number
  /** seconds kept after a sign's active part when another sign follows */
  tail?: number
}

interface Item { clip: Clip; inF: number; outF: number; start: number; dur: number }

/**
 * Plays a list of clips one after another with smooth cross-fades.
 * Between consecutive signs the "back to rest" part is skipped, so fingerspelling
 * flows like a real signer instead of dropping the hands after every letter.
 */
export class Sequencer {
  private items: Item[] = []
  private t = 0
  private playing = false
  private from: Pose = idlePose()       // pose shown when playback started (for the first cross-fade)
  private current: Pose = idlePose()
  private driven = new Set<string>(Object.keys(idlePose().bones))
  onEnd?: () => void
  onProgress?: (index: number, clip: Clip) => void
  private lastIndex = -1

  constructor(private vrm: VRM, private opts: SequencerOptions = {}) {
    applyPose(vrm, this.current, this.driven)
  }

  set speed(v: number) { this.opts.speed = v }

  play(clips: Clip[]) {
    const blend = this.opts.blend ?? 0.2
    const lead = this.opts.lead ?? 0.25
    const tail = this.opts.tail ?? 0.1
    this.items = []
    let start = 0
    clips.forEach((clip, i) => {
      const first = i === 0
      const last = i === clips.length - 1
      const inF = first ? 0 : Math.max(0, clip.active[0] - lead * clip.fps)
      const outF = last ? clip.frames - 1 : Math.min(clip.frames - 1, clip.active[1] + tail * clip.fps)
      const dur = (outF - inF) / clip.fps
      this.items.push({ clip, inF, outF, start, dur })
      start += Math.max(dur - blend, 0.05)
      for (const b of Object.keys(clip.tracks)) this.driven.add(b)
    })
    this.from = this.current
    this.t = 0
    this.lastIndex = -1
    this.playing = this.items.length > 0
  }

  stop() { this.playing = false }
  get isPlaying() { return this.playing }

  /** advance time and pose the avatar; call once per rendered frame */
  update(dt: number) {
    if (!this.playing) return
    const blend = this.opts.blend ?? 0.2
    this.t += dt * (this.opts.speed ?? 1)

    const at = (it: Item) => sampleClip(it.clip, it.inF + Math.min(this.t - it.start, it.dur) * it.clip.fps)
    let i = this.items.findIndex((it) => this.t < it.start + it.dur)
    const finished = i === -1
    if (finished) i = this.items.length - 1
    let pose = at(this.items[i])
    // cross-fade from the previous sign while this one starts
    if (i > 0 && this.t - this.items[i].start < blend) {
      const w = smooth((this.t - this.items[i].start) / blend)
      pose = blendPoses(at(this.items[i - 1]), pose, w)
    }
    // cross-fade from whatever was shown before play() was called
    if (this.t < blend) pose = blendPoses(this.from, pose, smooth(this.t / blend))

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
