import { useEffect, useRef, useState } from 'react'

/** A teacher video on a loop, with Slow and Replay. */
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
      </div>
      <div className="video-controls">
        <button className={`chip ${slow ? 'on' : ''}`} aria-pressed={slow} onClick={() => setSlow(!slow)}>Slow</button>
        <button className="chip" onClick={replay}>Replay</button>
      </div>
    </div>
  )
}
