import { pictureUrl, wordPicture } from '../lib/pictures'

/** A Fluent Emoji 3D picture (lib/pictures.ts): by emoji code, or the picture of a sign's word. */
export function Pic({ code, word, size = 48, className = '' }: { code?: string; word?: string; size?: number; className?: string }) {
  const src = code ? pictureUrl(code) : wordPicture(word ?? '')
  return <img src={src} width={size} height={size} alt="" aria-hidden className={`pic ${className}`} draggable={false} />
}
