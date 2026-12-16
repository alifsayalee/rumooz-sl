import type { ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { useBar } from '../lib/bar'

/** Puts its children in the lesson's bottom bar; `tone` colours the whole bar (after a try). */
export function Bar({ children, tone = '' }: { children: ReactNode; tone?: string }) {
  const el = useBar()
  if (!el) return <div className={`bar-inner ${tone}`}>{children}</div>
  return createPortal(<div className={`bar-inner ${tone}`}>{children}</div>, el)
}
