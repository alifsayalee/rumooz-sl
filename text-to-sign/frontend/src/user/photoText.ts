/**
 * Photo -> text for the user view, read by a Groq vision model on the server (POST /api/ocr, vite.speech.ts).
 * The photo is shrunk in the browser first (longest side 2000 px, JPEG): faster to send, well under Groq's
 * size limits, and still sharp enough to read. EXIF rotation from phone cameras is applied.
 * If Groq is not available (no key, offline, error), UserView falls back to the in-browser Tesseract reader.
 */
const MAX_SIDE = 2000

export interface PhotoText {
  /** the text in English (translated when the photo was in Urdu or another language) */
  english: string
  /** language of the text in the photo: en, ur, mixed, other (or '' when unknown) */
  language: string
  model: string
}

export class PhotoTextError extends Error {
  constructor(message: string, readonly needKey = false) { super(message) }
}

/** shrink a photo to a JPEG no larger than MAX_SIDE on its longest side */
export async function shrinkPhoto(file: File): Promise<Blob> {
  const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' })
  const scale = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height))
  const w = Math.max(1, Math.round(bmp.width * scale))
  const h = Math.max(1, Math.round(bmp.height * scale))
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  const g = c.getContext('2d')!
  g.fillStyle = '#fff'   // transparent PNGs: white paper, not black
  g.fillRect(0, 0, w, h)
  g.drawImage(bmp, 0, 0, w, h)
  bmp.close()
  const blob = await new Promise<Blob | null>((r) => c.toBlob(r, 'image/jpeg', 0.88))
  if (!blob) throw new PhotoTextError('Could not prepare the photo')
  return blob
}

export async function readPhotoText(file: File, signal?: AbortSignal): Promise<PhotoText> {
  const image = await shrinkPhoto(file)
  const r = await fetch('/api/ocr', { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: image, signal })
  const data = (await r.json().catch(() => ({ error: `Server error ${r.status}` }))) as Partial<PhotoText> & { error?: string; needKey?: boolean }
  if (!r.ok || data.error) throw new PhotoTextError(data.error ?? `Server error ${r.status}`, !!data.needKey)
  return { english: data.english ?? '', language: data.language ?? '', model: data.model ?? '' }
}
