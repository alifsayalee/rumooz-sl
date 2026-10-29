// Mirrors shared/clip_format.md — keep both in sync.

export interface Clip {
  format: 'psl-avatar-clip'
  version: number
  id: string
  gloss: string
  english?: string | null
  urdu?: string | null
  category?: string | null
  variant?: number
  fps: number
  frames: number
  /** [first, last] frame where the actual sign happens; outside it the hands travel from/to rest */
  active: [number, number]
  /** bone name -> flat quaternion list [x,y,z,w, x,y,z,w, ...] (one per frame), normalized-bone local rotations */
  tracks: Record<string, number[]>
  /** VRM expression name -> weight per frame (0..1) */
  expressions: Record<string, number[]>
  quality?: { reps_found: number; hand_coverage: number }
}

export interface ClipIndexEntry {
  file: string
  english?: string | null
  urdu?: string | null
  category?: string | null
  variant?: number
  frames: number
  quality?: { reps_found: number; hand_coverage: number }
}

/** gloss -> available clips (sign variants) */
export type ClipIndex = Record<string, ClipIndexEntry[]>

/** A full-body pose: bone -> quaternion [x,y,z,w], expression -> weight */
export interface Pose {
  bones: Record<string, [number, number, number, number]>
  expressions: Record<string, number>
}
