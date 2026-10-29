import { useEffect, useRef, useState } from 'react'
import type { VRM } from '@pixiv/three-vrm'
import { Sequencer, Stage, loadAvatar } from '../player'

export const AVATAR_URL = '/avatar/jensen1.vrm'

/** React glue: mounts a Stage into a div and loads the avatar. */
export function useAvatarStage() {
  const ref = useRef<HTMLDivElement>(null)
  const [state, setState] = useState<{ stage: Stage; vrm: VRM; seq: Sequencer } | null>(null)
  const [status, setStatus] = useState('loading avatar…')

  useEffect(() => {
    if (!ref.current) return
    const stage = new Stage(ref.current)
    let cancelled = false
    let off = () => {}
    loadAvatar(AVATAR_URL, (f) => setStatus(`loading avatar… ${Math.round(f * 100)}%`))
      .then((vrm) => {
        if (cancelled) return
        stage.setAvatar(vrm)
        const seq = new Sequencer(vrm)
        off = stage.onFrame((dt) => seq.update(dt))
        ;(window as any).__psl = { stage, vrm, seq }   // handy in the browser console
        setState({ stage, vrm, seq })
        setStatus('')
      })
      .catch((e) => setStatus(`could not load avatar: ${e.message}`))
    return () => { cancelled = true; off(); stage.dispose() }
  }, [])

  return { ref, ...state, status, setStatus }
}
