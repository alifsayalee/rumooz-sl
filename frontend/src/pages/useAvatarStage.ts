import { useEffect, useRef, useState } from 'react'
import { Color } from 'three'
import { VRMUtils, type VRM } from '@pixiv/three-vrm'
import { Sequencer, Stage, loadAvatar } from '../player'
import { AVATARS, useAvatar } from '../avatars'

export const AVATAR_URL = AVATARS.jensen.url

/** React glue: mounts a Stage into a div and loads the avatar picked in the header (see avatars.ts).
 *  App re-mounts the page when the avatar changes, so the avatar is fixed for this component's life. */
export function useAvatarStage() {
  const avatar = useAvatar()
  const ref = useRef<HTMLDivElement>(null)
  const [state, setState] = useState<{ stage: Stage; vrm: VRM; seq: Sequencer } | null>(null)
  const [status, setStatus] = useState('loading avatar…')

  useEffect(() => {
    if (!ref.current) return
    const stage = new Stage(ref.current)
    stage.scene.background = new Color(AVATARS[avatar].background)   // per avatar (avatars.ts)
    let cancelled = false
    let off = () => {}
    let loaded: VRM | null = null
    loadAvatar(AVATARS[avatar].url, (f) => setStatus(`loading avatar… ${Math.round(f * 100)}%`))
      .then((vrm) => {
        if (cancelled) { VRMUtils.deepDispose(vrm.scene); return }
        loaded = vrm
        stage.setAvatar(vrm)
        const seq = new Sequencer(vrm)
        off = stage.onFrame((dt) => seq.update(dt))
        ;(window as any).__psl = { stage, vrm, seq }   // handy in the browser console
        setState({ stage, vrm, seq })
        setStatus('')
      })
      .catch((e) => setStatus(`could not load avatar: ${e.message}`))
    return () => {
      cancelled = true
      off()
      if (loaded) VRMUtils.deepDispose(loaded.scene)   // free GPU memory when switching avatar
      stage.dispose()
    }
  }, [avatar])

  return { ref, ...state, status, setStatus, avatar }
}
