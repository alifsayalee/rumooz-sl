import { useEffect, useRef, useState } from 'react'
import { UI } from '../lib/pictures'
import { Pic } from './Pic'

/** A teacher video on a loop, with Slow (the turtle, as language apps mark slow playback) and Replay. */
export function SignVideo({ src, mirrored, available = true }: { src: string; mirrored: boolean; available?: boolean }) {
  const ref = useRef<HTMLVideoElement>(null)
  const [slow, setSlow] = useState(false)

  useEffect(() => {
    if (ref.current) ref.current.playbackRate = slow ? 0.5 : 1
  }, [slow, src])

  if (!available) {
    return <div className="video-missing">This teacher video is not on this computer yet. Run setup.bat to download the videos.</div>
  }
  const replay = () => { if (ref.current) { ref.current.currentTime = 0; void ref.current.play() } }
  return (
    <div className="sign-video">
      <div className="video-box">
        <video ref={ref} src={src} className={mirrored ? 'video mirrored' : 'video'} autoPlay loop muted playsInline
          onLoadedData={() => { if (ref.current) ref.current.playbackRate = slow ? 0.5 : 1 }} />
        <span className="video-tag">Teacher</span>
      </div>
      <div className="video-controls">
        <button className={`chip ${slow ? 'on' : ''}`} aria-pressed={slow} onClick={() => setSlow(!slow)}><Pic code={UI.turtle} size={24} />Slow</button>
        <button className="chip" onClick={replay}><Pic code={UI.replay} size={24} />Replay</button>
      </div>
    </div>
  )
}
