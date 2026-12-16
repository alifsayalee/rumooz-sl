/**
 * Live framing coach, before a try: is the learner placed the way the recogniser's training videos were filmed
 * (head to waist, shoulders and elbows in the picture, hands down)? Pure rules here (tested in coach.test.ts);
 * the camera loop is in components/Recorder.tsx. Points are MediaPipe pose points of the browser's own
 * HolisticLandmarker, the same model file the server uses, normalised 0..1 to the picture.
 * HFAD teacher videos (20 measured, at rest): shoulders at 57% of the height, elbows at 93% (just inside),
 * wrists below the picture, shoulders 32% of the width apart. So the rule is: shoulders and elbows inside,
 * hands may rest below the picture, shoulders at least half as wide as in HFAD.
 */
export interface P { x: number; y: number; visibility?: number }

export type Advice = 'no_person' | 'show_shoulders' | 'show_elbows' | 'come_closer' | 'center' | 'hands_down' | 'good'

export const ADVICE: Record<Advice, string> = {
  no_person: 'We can’t see you yet. Sit facing the camera.',
  show_shoulders: 'Move back so your shoulders are in the picture.',
  show_elbows: 'Move back a little more, so your elbows are in the picture too.',
  come_closer: 'Come a little closer to the camera.',
  center: 'Move to the middle of the picture.',
  hands_down: 'Good. Now put your hands down.',
  good: 'You’re in the right place. Press Record.',
}

const NOSE = 0, L_SH = 11, R_SH = 12, L_EL = 13, R_EL = 14, L_WR = 15, R_WR = 16
const EDGE = 0.02          // a point this close to the edge counts as outside
const MIN_SHOULDERS = 0.16 // shoulder width as a share of the picture's width: half of HFAD's 0.32 = too far away

const inside = (p?: P) => !!p && (p.visibility ?? 1) > 0.3 && p.x > EDGE && p.x < 1 - EDGE && p.y > EDGE && p.y < 1 - EDGE
/** elbows may touch the bottom edge (HFAD's sit at 93%, some at 99%); outside means below or beside the picture */
const elbowIn = (p?: P) => !!p && p.x > 0 && p.x < 1 && p.y < 1

export function advise(pose: P[] | undefined): Advice {
  if (!pose || pose.length < 17 || !inside(pose[NOSE])) return 'no_person'
  if (!inside(pose[L_SH]) || !inside(pose[R_SH])) return 'show_shoulders'
  if (!elbowIn(pose[L_EL]) || !elbowIn(pose[R_EL])) return 'show_elbows'
  if (Math.abs(pose[L_SH].x - pose[R_SH].x) < MIN_SHOULDERS) return 'come_closer'
  if (pose[NOSE].x < 0.25 || pose[NOSE].x > 0.75) return 'center'
  const raised = (w: P, e: P) => inside(w) && w.y < e.y - 0.03     // wrist above its elbow
  if (raised(pose[L_WR], pose[L_EL]) || raised(pose[R_WR], pose[R_EL])) return 'hands_down'
  return 'good'
}
