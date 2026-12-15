import { useEffect, useRef, useState } from 'react'

/** A reference sign video with Slow, Replay and Loop, mirrored when the learner wants. */
export function SignVideo({ src, mirrored, available = true }: { src: string; mirrored: boolean; available?: boolean }) {
  const ref = useRef<HTMLVideoElement>(null)
  const [slow, setSlow] = useState(false)
  const [loop, setLoop] = useState(true)

  useEffect(() => {
    if (ref.current) ref.current.playbackRate = slow ? 0.5 : 1
  }, [slow, src])

  if (!available) {
    return <div className="video-missing">This teacher video is not on this computer yet. Run setup.bat to download the videos.</div>
  }
  const replay = () => { if (ref.current) { ref.current.currentTime = 0; void ref.current.play() } }
  return (
    <div className="sign-video">
      <video ref={ref} src={src} className={mirrored ? 'video mirrored' : 'video'} autoPlay loop={loop} muted playsInline
        onLoadedData={() => { if (ref.current) ref.current.playbackRate = slow ? 0.5 : 1 }} />
      <div className="video-controls">
        <button className={`btn small ${slow ? 'on' : ''}`} aria-pressed={slow} onClick={() => setSlow(!slow)}>Slow</button>
        <button className="btn small" onClick={replay}>Replay</button>
        <button className={`btn small ${loop ? 'on' : ''}`} aria-pressed={loop} onClick={() => { setLoop(!loop); if (!loop) replay() }}>Loop</button>
      </div>
    </div>
  )
}
