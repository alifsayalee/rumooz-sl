import { useEffect, useState, type RefObject } from 'react'
import type { HolisticLandmarker } from '@mediapipe/tasks-vision'
import { advise, type Advice } from './coach'

/**
 * Runs MediaPipe Holistic in the browser on the live camera, about 6 times a second, while `active`, and
 * returns the framing advice (lib/coach.ts). The model file is the server's own (/api/landmark-model), the
 * WASM files come with the page (/mediapipe-wasm). If either cannot load, it returns null and the page
 * shows its plain hint instead: the coach helps, it never blocks a try.
 */
let landmarker: Promise<HolisticLandmarker> | null = null
function getLandmarker(): Promise<HolisticLandmarker> {
  if (!landmarker) {
    landmarker = (async () => {
      const { FilesetResolver, HolisticLandmarker } = await import('@mediapipe/tasks-vision')
      const files = await FilesetResolver.forVisionTasks('/mediapipe-wasm')
      return HolisticLandmarker.createFromOptions(files, {
        baseOptions: { modelAssetPath: '/api/landmark-model', delegate: 'CPU' }, runningMode: 'VIDEO',
      })
    })()
    landmarker.catch(() => { landmarker = null })
  }
  return landmarker
}

export function useCoach(video: RefObject<HTMLVideoElement | null>, active: boolean): Advice | null {
  const [advice, setAdvice] = useState<Advice | null>(null)
  useEffect(() => {
    if (!active) return
    let stop = false
    let timer: ReturnType<typeof setTimeout> | undefined
    let last = 0
    getLandmarker().then(lm => {
      const tick = () => {
        if (stop) return
        const v = video.current
        if (v && v.readyState >= 2 && v.videoWidth) {
          const now = Math.max(performance.now(), last + 1)   // VIDEO mode needs rising timestamps
          last = now
          try { setAdvice(advise(lm.detectForVideo(v, now).poseLandmarks?.[0])) } catch { /* one bad frame */ }
        }
        timer = setTimeout(tick, 160)
      }
      tick()
    }).catch(() => setAdvice(null))
    return () => { stop = true; clearTimeout(timer) }
  }, [video, active])
  return active ? advice : null
}
