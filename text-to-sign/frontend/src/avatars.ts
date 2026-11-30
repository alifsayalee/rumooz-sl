import { createContext, useContext } from 'react'
import { ClipLoader } from './player'

/**
 * Avatars the user can pick (header of every page). Clips store bone rotations, so every avatar can
 * play every clip. Only the hand-contact step (backend contact_v3) depends on hand size, so an avatar
 * can have its own clip folders: `tuned` lists the pipelines that have one, served at
 * `<base>_<key>` (e.g. /clips_v4_miko, built by backend/pipeline/build_clips_v4_miko.py).
 * Without a tuned folder the avatar plays the Jensen clips.
 */
/** background: colour behind the avatar (hex) */
type Avatar = { label: string; url: string; tuned: readonly string[]; credit: string; background: number }
export type AvatarKey = 'jensen' | 'miko'
export const AVATARS: Record<AvatarKey, Avatar> = {
  jensen: { label: 'Jensen', url: '/avatar/jensen1.vrm', tuned: [], credit: '', background: 0x000000 },
  miko: { label: 'Miko', url: '/avatar/miko.vrm', tuned: ['v4'], credit: 'Miko avatar by Waleed', background: 0xeef1f5 },
}
export const AVATAR_KEYS = Object.keys(AVATARS) as AvatarKey[]
const STORAGE_KEY = 'psl-avatar'

/** ?avatar=miko, else the last choice, else Jensen */
export function initialAvatar(): AvatarKey {
  const q = new URLSearchParams(location.search).get('avatar')
  if (q && q in AVATARS) return q as AvatarKey
  try {
    const saved = localStorage.getItem(STORAGE_KEY)
    if (saved && saved in AVATARS) return saved as AvatarKey
  } catch { /* storage not available */ }
  return 'jensen'
}

export function saveAvatar(key: AvatarKey) {
  try { localStorage.setItem(STORAGE_KEY, key) } catch { /* ignore */ }
}

export const AvatarContext = createContext<AvatarKey>('jensen')
export const useAvatar = () => useContext(AvatarContext)

/** Loader for one pipeline's clips: the avatar's own folder if it has one (falls back to the Jensen clips). */
export function clipLoaderFor(avatar: AvatarKey, pipeline: string, baseUrl: string) {
  const a = AVATARS[avatar]
  return a.tuned.includes(pipeline) ? new ClipLoader(`${baseUrl}_${avatar}`, baseUrl) : new ClipLoader(baseUrl)
}

/** true if the avatar plays clips made for its own hands with this pipeline */
export function isTuned(avatar: AvatarKey, pipeline: string, loader: ClipLoader) {
  return avatar === 'jensen' || (AVATARS[avatar].tuned.includes(pipeline) && !loader.usingFallback)
}
