import { useEffect, useRef } from 'react'

/** A looping muted video that plays only while it is on screen (the home page has one per unit). */
export function usePlayInView<T extends HTMLVideoElement>() {
  const ref = useRef<T>(null)
  useEffect(() => {
    const v = ref.current
    if (!v || typeof IntersectionObserver === 'undefined') return
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) void v.play().catch(() => {}); else v.pause() })
    io.observe(v)
    return () => io.disconnect()
  }, [])
  return ref
}
