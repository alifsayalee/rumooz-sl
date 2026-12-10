import { useEffect, useRef, useState } from 'react'

/**
 * "Take photo" for the Document reader.
 *  - Phones / tablets: the native camera app (file input with capture="environment") - better focus and flash,
 *    and it works even when the page is opened over plain http on the Wi-Fi (http://192.168.x.x:5173).
 *  - Laptops: a live webcam preview with a Capture button (CameraCapture below). Browsers allow the webcam only
 *    on https or http://localhost; anywhere else the native picker is used instead.
 */

export const canUseWebcam = () => !!navigator.mediaDevices?.getUserMedia && window.isSecureContext
/** touch-first device (phone/tablet), or no webcam access: use the device's own camera app / photo picker */
export const preferNativeCamera = () => matchMedia('(pointer: coarse)').matches || !canUseWebcam()

function cameraError(e: unknown): string {
  const name = (e as { name?: string })?.name
  if (name === 'NotAllowedError') return 'Camera access was blocked. Allow it in the browser (address bar) and try again.'
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'No camera found on this device.'
  if (name === 'NotReadableError') return 'The camera is busy in another app. Close it and try again.'
  return `Could not start the camera: ${(e as Error)?.message ?? e}`
}

type Props = {
  onPhoto: (file: File) => void
  onClose: () => void
  /** pick a photo from a file instead ("Choose from files") */
  onFallback: () => void
}

/** live webcam preview with a Capture button (laptops) */
export default function CameraCapture({ onPhoto, onClose, onFallback }: Props) {
  const video = useRef<HTMLVideoElement>(null)
  const [ready, setReady] = useState(false)
  const [error, setError] = useState('')
  const close = useRef(onClose)
  close.current = onClose   // the parent's callback may change every render; the camera must not restart

  useEffect(() => {
    let stream: MediaStream | null = null
    let cancelled = false
    navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false,
    }).then((s) => {
      if (cancelled) { s.getTracks().forEach((t) => t.stop()); return }
      stream = s
      if (video.current) { video.current.srcObject = s; void video.current.play().catch(() => {}) }
    }).catch((e) => { if (!cancelled) setError(cameraError(e)) })
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') close.current() }
    window.addEventListener('keydown', onKey)
    return () => {
      cancelled = true
      stream?.getTracks().forEach((t) => t.stop())   // turn the camera light off
      window.removeEventListener('keydown', onKey)
    }
  }, [])

  function capture() {
    const v = video.current
    if (!v || !v.videoWidth) return
    const c = document.createElement('canvas')
    c.width = v.videoWidth
    c.height = v.videoHeight
    c.getContext('2d')!.drawImage(v, 0, 0)
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')
    c.toBlob((b) => { if (b) onPhoto(new File([b], `camera-photo-${stamp}.jpg`, { type: 'image/jpeg' })) }, 'image/jpeg', 0.92)
  }

  return (
    <div className="camera-modal" role="dialog" aria-label="Take a photo of a document" onClick={onClose}>
      <div className="camera-box" onClick={(e) => e.stopPropagation()}>
        <video ref={video} playsInline muted onLoadedMetadata={() => setReady(true)} />
        {error
          ? <p className="warn">{error}</p>
          : <p className="muted">Hold the page flat and straight, fill the frame, use good light and avoid glare.</p>}
        <div className="row center">
          {!error && <button className="primary" disabled={!ready} onClick={capture}>Capture</button>}
          {/* always offered: a photo already on this computer (also the way out if the camera does not start) */}
          <button className={error ? 'primary' : ''} onClick={onFallback}>Choose from files</button>
          <button onClick={onClose}>Cancel</button>
        </div>
      </div>
    </div>
  )
}
