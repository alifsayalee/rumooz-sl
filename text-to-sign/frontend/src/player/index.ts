// Public API of the player. Plain TypeScript + three.js, no React,
// so the same files can run inside the mobile app later.
export { Stage } from './stage'
export { loadAvatar, REQUIRED_BONES } from './loadAvatar'
export { ClipLoader } from './clipLoader'
export { Sequencer } from './sequencer'
export { sampleClip, blendPoses, applyPose, idlePose } from './pose'
export { buildLookup, planSigns, planFiles, pickEntry, normalize, pslOrder, clauseStarts } from './textToSigns'
export type { SignStep, SignLookup } from './textToSigns'
export type { Clip, ClipIndex, ClipIndexEntry, Pose } from './types'
