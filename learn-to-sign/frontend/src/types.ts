/** Shapes of what learn-to-sign/backend/server/app.py sends. */

export interface Word {
  gloss: string            // HFAD video name, e.g. "mother", "aao"
  word: string             // what the learner reads, e.g. "mother", "come"
  urdu: string
  roman_urdu: string
  meanings: string
  model_label: string      // the recogniser's label; empty for watch-only sentences
  in_unseen_people_test: boolean
  people_in_training: number
  tested: string           // our own recordings: "yes", "no" or "" (not yet)
  graded: boolean          // the camera try gets a verdict (results/word_evidence.csv); else record and compare
  video: string
  video_available: boolean
}

export interface Lesson { id: string; title: string; words: Word[]; watch: Word[] }
export interface Unit { id: string; title: string; goal: string; lessons: Lesson[] }
export interface Course { status: string; units: Unit[] }

export interface Status {
  recogniser: { state: string; error: string; words: number | null }
  landmark_model: boolean
  reference_videos: boolean
  not_sure_pct: number
  avatar: boolean          // Waleed's avatar and its clips are on this computer
}

export type Verdict = 'pass' | 'not_sure' | 'try_again' | 'no_sign' | 'no_model' | 'error'

export interface Overlay { t_ms: number[]; frames: ([number, number] | null)[][] }

export interface TryResult {
  word: string
  verdict: Verdict
  message: string
  top: [string, number][]
  checks: Record<string, { ok: boolean; code: string; message: string; details: Record<string, unknown> }>
  decision: { first: string; first_pct: number; target_rank: number | null } | null
  overlay?: Overlay
  ms: Record<string, number>
}
