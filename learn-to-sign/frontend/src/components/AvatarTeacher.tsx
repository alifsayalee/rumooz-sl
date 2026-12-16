import { useEffect, useState } from 'react'
import { Color } from 'three'
import { AvatarContext } from '@t2s/avatars'
import { useAvatarStage } from '@t2s/pages/useAvatarStage'
import { ClipLoader, planFiles, planSigns, type Clip } from '@t2s/player'
import synonyms from '@t2s/player/signSynonyms.json'
import { UI } from '../lib/pictures'
import { Pic } from './Pic'
import { clipSource, loadHfadIndex, newHfadLoader, signLibrary, type SignLibrary } from '@t2s/signSources'

/**
 * Waleed's avatar (text-to-sign) signing one word, on a loop, with Slow and Replay like the teacher video.
 * The player, the avatar and the word-to-sign lookup are his code, unchanged; the clips come from his
 * data folders, served by our server (backend/server/app.py). Loaded only when the learner picks the avatar.
 * A word the avatar has no whole sign for (it would fingerspell it) is reported with onMissing.
 */
type Library = { lib: SignLibrary; clipOf: (file: string) => Promise<Clip> }
let library: Promise<Library> | null = null
function getLibrary(): Promise<Library> {
  if (!library) {
    const psl = new ClipLoader('/clips_v4'), hfad = newHfadLoader()
    library = Promise.all([psl.index(), loadHfadIndex(hfad)])
      .then(([index, hfadIndex]) => ({ lib: signLibrary(index, hfadIndex, synonyms), clipOf: clipSource(psl, hfad) }))
    library.catch(() => { library = null })
  }
  return library
}

export default function AvatarTeacher(props: { word: string; mirrored: boolean; onMissing: () => void }) {
  return <AvatarContext.Provider value="jensen"><Stage {...props} /></AvatarContext.Provider>
}

function Stage({ word, mirrored, onMissing }: { word: string; mirrored: boolean; onMissing: () => void }) {
  const { ref, stage, seq, status } = useAvatarStage()
  const [clips, setClips] = useState<Clip[] | null>(null)
  const [slow, setSlow] = useState(false)

  useEffect(() => { if (stage) stage.scene.background = new Color('#e9eef0') }, [stage])
  useEffect(() => {
    let gone = false
    getLibrary().then(async ({ lib, clipOf }) => {
      const steps = planSigns(word, lib.index, lib.lookup, 1, { dropFillers: false, pslOrder: false })
      if (!steps.length || steps.some(s => s.kind !== 'word')) { onMissing(); return }
      const c = await Promise.all(planFiles(steps).map(clipOf))
      if (!gone) setClips(c)
    }).catch(() => { if (!gone) onMissing() })
    return () => { gone = true }
  }, [word])   // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!seq || !clips) return
    let t: ReturnType<typeof setTimeout> | undefined
    const play = () => seq.play(clips)
    seq.onEnd = () => { t = setTimeout(play, 700) }
    play()
    return () => { clearTimeout(t); seq.onEnd = undefined; seq.stop() }
  }, [seq, clips])
  useEffect(() => { if (seq) seq.speed = slow ? 0.5 : 1 }, [seq, slow])

  return (
    <div className="sign-video">
      <div className="avatar-box">
        <div ref={ref} className={mirrored ? 'avatar-stage mirrored' : 'avatar-stage'} />
        {(status || !clips) && <div className="avatar-wait">Loading the teacher…</div>}
        <span className="video-tag blue">Avatar</span>
      </div>
      <div className="video-controls">
        <button className={`chip ${slow ? 'on' : ''}`} aria-pressed={slow} onClick={() => setSlow(!slow)}><Pic code={UI.turtle} size={24} />Slow</button>
        <button className="chip" onClick={() => clips && seq?.play(clips)}><Pic code={UI.replay} size={24} />Replay</button>
      </div>
    </div>
  )
}
