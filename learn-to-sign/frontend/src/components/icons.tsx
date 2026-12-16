/** Small line icons drawn inline (no icon library). */
const P = { fill: 'none', stroke: 'currentColor', strokeWidth: 2.2, strokeLinecap: 'round', strokeLinejoin: 'round' } as const

export const Check = ({ size = 28 }: { size?: number }) =>
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden {...P}><path d="M5 12.5l4.5 4.5L19 7.5" /></svg>
export const Question = ({ size = 28 }: { size?: number }) =>
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden {...P}><path d="M9 9.2a3 3 0 1 1 4.2 2.8c-.8.4-1.2 1-1.2 1.8v.7" /><path d="M12 18h.01" /></svg>
export const Retry = ({ size = 28 }: { size?: number }) =>
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden {...P}><path d="M4 12a8 8 0 1 0 2.4-5.7" /><path d="M4 4v4.5h4.5" /></svg>
export const Minus = ({ size = 28 }: { size?: number }) =>
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden {...P}><path d="M6 12h12" /></svg>
export const Eye = ({ size = 28 }: { size?: number }) =>
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden {...P}><path d="M2.5 12s3.5-6.5 9.5-6.5S21.5 12 21.5 12s-3.5 6.5-9.5 6.5S2.5 12 2.5 12z" /><circle cx="12" cy="12" r="2.8" /></svg>
export const Close = ({ size = 20 }: { size?: number }) =>
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden {...P}><path d="M6 6l12 12M18 6L6 18" /></svg>
export const Camera = ({ size = 26 }: { size?: number }) =>
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden {...P}><path d="M15 10l5-3v10l-5-3" /><rect x="3" y="6" width="12" height="12" rx="2.5" /><path d="M3 3l18 18" /></svg>
export const Lock = ({ size = 20 }: { size?: number }) =>
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden {...P}><rect x="5" y="11" width="14" height="10" rx="2.5" /><path d="M8 11V8a4 4 0 0 1 8 0v3" /></svg>
export const Arrow = ({ size = 22, left = false }: { size?: number; left?: boolean }) =>
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden {...P}>{left ? <path d="M15 5l-7 7 7 7" /> : <path d="M9 5l7 7-7 7" />}</svg>
export const Hand = ({ size = 18 }: { size?: number }) =>
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden {...P} stroke="#fff">
    <path d="M8 12V6.5a1.5 1.5 0 0 1 3 0V11M11 10V5a1.5 1.5 0 0 1 3 0v6M14 10.5V7a1.5 1.5 0 0 1 3 0v6.5a6 6 0 0 1-6 6h-.5a6 6 0 0 1-5-2.7L4 14a1.5 1.5 0 0 1 2.5-1.6L8 14" />
  </svg>
