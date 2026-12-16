import { createContext, useContext } from 'react'

/** The lesson's bottom action bar (as in language apps: Skip on the left, the main button on the right).
 *  Lesson and Review provide the element; the screens inside put their buttons there with a portal. */
export const BarSlot = createContext<HTMLElement | null>(null)
export const useBar = () => useContext(BarSlot)
