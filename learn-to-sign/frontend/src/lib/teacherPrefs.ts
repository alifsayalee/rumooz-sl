import { createContext, useEffect, useState } from 'react'

/** true when Waleed's avatar and its clips are on this computer (from /api/status). */
export const AvatarReady = createContext(false)

export type TeacherView = 'video' | 'avatar'
const KEY = 'rumooz-teacher'

/** The learner's last choice of teacher (video or avatar), kept in this browser. */
export function useTeacherView(): [TeacherView, (v: TeacherView) => void] {
  const [v, setV] = useState<TeacherView>(() => {
    try { return localStorage.getItem(KEY) === 'avatar' ? 'avatar' : 'video' } catch { return 'video' }
  })
  useEffect(() => { try { localStorage.setItem(KEY, v) } catch { /* storage off */ } }, [v])
  return [v, setV]
}
