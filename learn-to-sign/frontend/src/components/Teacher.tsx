import { lazy, Suspense, useContext, useState } from 'react'
import { AvatarReady, useTeacherView } from '../lib/teacherPrefs'
import type { Word } from '../types'
import { SignVideo } from './SignVideo'

const AvatarTeacher = lazy(() => import('./AvatarTeacher'))

/**
 * The teacher for one sign: the signer's video, or Waleed's avatar signing the same word. A Video / Avatar
 * switch appears only when both exist for this word; otherwise the one that exists is shown, with no label.
 */
export function Teacher({ word, mirrored }: { word: Word; mirrored: boolean }) {
  const avatarOn = useContext(AvatarReady)
  const [choice, setChoice] = useTeacherView()
  const [noAvatarSign, setNoAvatarSign] = useState(false)
  const hasVideo = word.video_available
  const hasAvatar = avatarOn && !noAvatarSign
  const view = !hasVideo && hasAvatar ? 'avatar' : hasAvatar ? choice : 'video'
  return (
    <div className="teacher">
      {view === 'avatar'
        ? <Suspense fallback={<div className="video waiting">Loading the teacher…</div>}>
            <AvatarTeacher word={word.word} mirrored={mirrored} onMissing={() => setNoAvatarSign(true)} />
          </Suspense>
        : <SignVideo src={word.video} mirrored={mirrored} available={hasVideo} />}
      {view === 'avatar' && hasVideo && word.graded && (
        <p className="teacher-note">The camera learned this sign from real signers. If your try does not pass, copy the Video.</p>
      )}
      {hasVideo && hasAvatar && (
        <div className="seg" role="group" aria-label="Teacher">
          <button className={view === 'video' ? 'on' : ''} aria-pressed={view === 'video'} onClick={() => setChoice('video')}>Video</button>
          <button className={view === 'avatar' ? 'on' : ''} aria-pressed={view === 'avatar'} onClick={() => setChoice('avatar')}>Avatar</button>
        </div>
      )}
    </div>
  )
}
