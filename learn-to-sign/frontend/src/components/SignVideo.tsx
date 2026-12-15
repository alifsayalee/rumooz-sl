import { useEffect, useRef, useState } from 'react'

/** A reference sign video: plays on a loop, can be slowed down, and is mirrored when the learner wants. */
export function SignVideo({ src, mirrored, available = true }: { src: string; mirrored: boolean; available?: boolean }) {
  const ref = useRef<HTMLVideoElement>(null)
  const [slow, setSlow] = useState(false)

  useEffect(() => {
    if (ref.current) ref.current.playbackRate = slow ? 0.5 : 1
  }, [slow, src])

  if (!available) {
    return <div className="video missing">Reference video not downloaded yet (see learn-to-sign/README.md, "Set up").</div>
  }
  return (
    <div className="sign-video">
      <video ref={ref} src={src} className={mirrored ? 'video mirrored' : 'video'} autoPlay loop muted playsInline
        onLoadedData={() => { if (ref.current) ref.current.playbackRate = slow ? 0.5 : 1 }} />
      <div className="video-controls">
        <button className={slow ? '' : 'on'} onClick={() => setSlow(false)}>Normal speed</button>
        <button className={slow ? 'on' : ''} onClick={() => setSlow(true)}>Slow</button>
        <button onClick={() => { if (ref.current) { ref.current.currentTime = 0; void ref.current.play() } }}>Replay</button>
      </div>
    </div>
  )
}
