import { useEffect, useRef } from 'react'
import { draw } from '../lib/skeleton'
import type { Overlay } from '../types'

/** The learner's own try, played back on a loop with the points the computer found drawn on top. */
export function OwnReplay({ url, overlay, mirrored }: { url: string; overlay?: Overlay; mirrored: boolean }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    let frame = 0
    const paint = () => {
      const v = videoRef.current, c = canvasRef.current
      if (v && c && overlay) {
        if (c.width !== v.videoWidth && v.videoWidth) { c.width = v.videoWidth; c.height = v.videoHeight }
        const ctx = c.getContext('2d')
        if (ctx) draw(ctx, overlay, v.currentTime * 1000)
      }
      frame = requestAnimationFrame(paint)
    }
    frame = requestAnimationFrame(paint)
    return () => cancelAnimationFrame(frame)
  }, [overlay])

  return (
    <div className={mirrored ? 'own-replay mirrored' : 'own-replay'}>
      <video ref={videoRef} src={url} className="video" autoPlay loop muted playsInline />
      <canvas ref={canvasRef} className="overlay" />
    </div>
  )
}
