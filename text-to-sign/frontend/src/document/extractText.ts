/**
 * Uploaded document -> plain text paragraphs, entirely in the browser (nothing is sent to a server).
 *  - .txt / .md : read as UTF-8; blank lines separate paragraphs
 *  - .pdf       : pdf.js text layer; lines are joined back into paragraphs by their vertical spacing.
 *                 A PDF with no text layer (a scan) is read with OCR, page by page.
 *  - .docx      : word/document.xml read straight from the zip (no extra library)
 *  - images     : .png / .jpg / .webp / .bmp photos or scans, read with OCR
 * OCR = Tesseract.js (Apache-2.0, free, runs in the browser). The first OCR downloads the engine and the
 * language data (English about 10 MB) from the jsdelivr CDN; the browser caches them after that.
 * Old binary .doc files are not supported: save them as .docx first.
 */
import type { Worker } from 'tesseract.js'
import { guessOrientation } from './orientation'

export interface ExtractedDoc {
  name: string
  kind: 'pdf' | 'docx' | 'text' | 'image'
  paragraphs: string[]
  pages?: number
  /** true if the text came from OCR (it may contain reading mistakes) */
  ocr?: boolean
  /** OCR lines left out as unreadable (usually photos or drawings on the page) */
  ocrSkipped?: number
}

export interface ExtractOptions {
  /** Tesseract language code(s): 'eng', or 'eng+urd' for English and Urdu */
  ocrLang?: string
  signal?: AbortSignal
}

export const IMAGE_EXT = ['png', 'jpg', 'jpeg', 'webp', 'bmp']
export const ACCEPT = '.pdf,.docx,.txt,.md,.png,.jpg,.jpeg,.webp,.bmp,application/pdf,' +
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain,image/png,image/jpeg,image/webp,image/bmp'
export const MAX_BYTES = 25 * 1024 * 1024
/** scanned PDFs: OCR at most this many pages (about 2-5 s a page) */
export const MAX_OCR_PAGES = 30

export async function extractText(file: File, onProgress?: (msg: string) => void, opts: ExtractOptions = {}): Promise<ExtractedDoc> {
  const name = file.name
  const ext = name.toLowerCase().split('.').pop() ?? ''
  if (file.size > MAX_BYTES) throw new Error(`File is too big (${(file.size / 1e6).toFixed(1)} MB, limit ${MAX_BYTES / 1e6} MB).`)
  if (ext === 'pdf' || file.type === 'application/pdf') {
    const data = await file.arrayBuffer()
    const { paragraphs, pages } = await pdfParagraphs(data.slice(0), onProgress)   // pdf.js takes over the buffer it gets
    // a scanned PDF has no (or almost no) text layer: read the page images instead
    if (paragraphs.join(' ').replace(/\s/g, '').length < 20 * pages) {
      const ocr = await pdfOcr(data, opts, onProgress)
      return { name, kind: 'pdf', paragraphs: ocr.paragraphs, pages: ocr.pages, ocr: true, ocrSkipped: ocr.skipped }
    }
    return { name, kind: 'pdf', paragraphs, pages }
  }
  if (ext === 'docx') return { name, kind: 'docx', paragraphs: await docxParagraphs(await file.arrayBuffer()) }
  if (ext === 'doc') throw new Error('Old Word .doc files are not supported. Open it in Word and "Save as" .docx, then upload that.')
  if (IMAGE_EXT.includes(ext) || file.type.startsWith('image/')) {
    const [page] = await ocrPages([() => uprightImage(file)], opts, onProgress, () => 'the image')
    return { name, kind: 'image', paragraphs: page.paragraphs, ocr: true, ocrSkipped: page.skipped }
  }
  if (ext === 'txt' || ext === 'md' || file.type.startsWith('text/')) return { name, kind: 'text', paragraphs: textParagraphs(await file.text()) }
  throw new Error(`Unsupported file type ".${ext}". Upload a PDF, a Word .docx, a .txt file or a photo (JPG, PNG).`)
}

/** pasted or .txt text: blank lines separate paragraphs, single line breaks are joined */
export function textParagraphs(text: string): string[] {
  return text
    .replace(/\r\n?/g, '\n')
    .split(/\n\s*\n/)
    .map((p) => p.replace(/\s*\n\s*/g, ' ').replace(/\s+/g, ' ').trim())
    .filter(Boolean)
}

// ---------------------------------------------------------------- OCR clean-up

/** one line as Tesseract reports it: text, confidence 0-100, vertical position */
export interface OcrLine { text: string; confidence: number; y0: number; y1: number }

/** real text lines usually score 85-97; photo texture read as letters ("= 3 Sy 'W") scores 10-70 */
const MIN_LINE_CONFIDENCE = 70
const FALLBACK_CONFIDENCE = 45   // used only if no line reaches MIN_LINE_CONFIDENCE (a blurry page)

/**
 * Looks like real words: mostly letters/digits, and most chunks are words of 2+ letters or numbers.
 * Photo texture read as text is mostly single letters and symbols ("\ EN \ \ NE NN a \ WN 0").
 */
export function wordLike(text: string) {
  const chars = text.replace(/\s/g, '')
  if (!chars) return false
  const good = (chars.match(/[\p{L}\p{N}]/gu) ?? []).length
  if (good / chars.length < 0.6) return false
  const tokens = text.trim().split(/\s+/)
  const words = tokens.filter((t) => /\p{L}{2,}/u.test(t) || /\p{N}{2,}/u.test(t))
  return words.length >= 1 && words.length / tokens.length >= 0.5
}

/**
 * OCR lines -> paragraphs, leaving out what Tesseract could not really read (photos, drawings, logos).
 * A new paragraph starts after a skipped line, at a bigger gap between lines, or where the text jumps back up
 * (next column). Tesseract's own paragraph marks are not used: on photos it often splits every line.
 */
export function ocrLinesToParagraphs(lines: OcrLine[]): { paragraphs: string[]; skipped: number } {
  const usable = lines.filter((l) => l.text.trim())
  const pick = (min: number) => usable.filter((l) => l.confidence >= min && wordLike(l.text))
  let kept = pick(MIN_LINE_CONFIDENCE)
  if (!kept.length) kept = pick(FALLBACK_CONFIDENCE)
  const keep = new Set(kept)
  const heights = kept.map((l) => l.y1 - l.y0).sort((a, b) => a - b)
  const lineH = heights[Math.floor(heights.length / 2)] || 20
  const paragraphs: string[] = []
  let para = ''
  let prev: OcrLine | null = null
  const flush = () => { const p = para.replace(/\s+/g, ' ').trim(); if (p) paragraphs.push(p); para = '' }
  for (const l of usable) {
    if (!keep.has(l)) { flush(); prev = null; continue }
    if (prev && (l.y0 - prev.y1 > 0.8 * lineH || l.y1 < prev.y0)) flush()
    const t = l.text.trim()
    // a word broken at the end of a line ("tractor-" + "trolleys") is joined without a space
    para = para && /\p{L}-$/u.test(para) ? para + t : para ? `${para} ${t}` : t
    prev = l
  }
  flush()
  return { paragraphs, skipped: usable.length - kept.length }
}

// ---------------------------------------------------------------- OCR

const cancelled = () => new DOMException('Cancelled', 'AbortError')

// One Tesseract worker, kept running between photos (starting one takes 1-2 s), closed after 5 idle minutes.
// warmUpOcr() starts it early, e.g. when the camera or file picker opens, so it is ready when the photo is.
let ocrWorker: { lang: string; worker: Promise<Worker> } | null = null
let idleTimer: ReturnType<typeof setTimeout> | undefined
let progressSink: ((m: { status: string; progress: number }) => void) | null = null
const IDLE_MS = 5 * 60 * 1000

function getWorker(lang: string): Promise<Worker> {
  clearTimeout(idleTimer)
  if (ocrWorker?.lang === lang) return ocrWorker.worker
  if (ocrWorker) { const old = ocrWorker.worker; void old.then((w) => w.terminate()).catch(() => {}) }
  const worker = import('tesseract.js').then(({ createWorker }) =>
    createWorker(lang, 1, { logger: (m) => progressSink?.(m) }))
  ocrWorker = { lang, worker }
  worker.catch(() => { if (ocrWorker?.worker === worker) ocrWorker = null })   // try again next time
  return worker
}

function releaseWorkerLater() {
  clearTimeout(idleTimer)
  idleTimer = setTimeout(() => {
    const w = ocrWorker?.worker
    ocrWorker = null
    void w?.then((x) => x.terminate()).catch(() => {})
  }, IDLE_MS)
}

/** start loading OCR in the background (first time: downloads the engine and language data) */
export function warmUpOcr(lang = 'eng') {
  getWorker(lang).then(releaseWorkerLater, () => {})
}

/**
 * Run Tesseract on images one after another (one worker, reused). `label(i)` names image i in progress messages.
 * Tesseract.js is loaded only when OCR is needed (it is large).
 */
async function ocrPages(images: (() => Promise<HTMLCanvasElement>)[], opts: ExtractOptions,
  onProgress: ((msg: string) => void) | undefined, label: (i: number) => string): Promise<{ paragraphs: string[]; skipped: number }[]> {
  const lang = opts.ocrLang ?? 'eng'
  let current = 0
  onProgress?.('starting OCR…')
  progressSink = (m) => {
    if (m.status === 'recognizing text') onProgress?.(`reading text (OCR) from ${label(current)}… ${Math.round(m.progress * 100)}%`)
    else if (/load/.test(m.status)) onProgress?.(`loading OCR (${lang})… the first time this downloads the language data`)
  }
  const worker = await getWorker(lang)
  const out: { paragraphs: string[]; skipped: number }[] = []
  try {
    for (current = 0; current < images.length; current++) {
      if (opts.signal?.aborted) throw cancelled()
      const img = prepareForOcr(await images[current]())
      const read = async (c: HTMLCanvasElement) => {
        const { data } = await worker.recognize(c, {}, { text: true, blocks: true })
        // every line with its confidence and position, so unreadable parts (photos) can be left out
        const lines: OcrLine[] = []
        for (const b of data.blocks ?? []) for (const p of b.paragraphs) for (const l of p.lines) {
          lines.push({ text: l.text, confidence: l.confidence, y0: l.bbox.y0, y1: l.bbox.y1 })
        }
        return { conf: data.confidence, ...ocrLinesToParagraphs(lines) }
      }
      // read it the way round the pixels suggest first (orientation.ts); only if that reading is poor,
      // try the other ways round and keep the most confident reading
      let best: Awaited<ReturnType<typeof read>> | null = null
      for (const deg of rotationsToTry(img)) {
        if ((best && best.conf >= GOOD_PAGE_CONFIDENCE) || opts.signal?.aborted) break
        if (deg !== 0) onProgress?.(`turning ${label(current)} ${deg === 180 ? 'upside down' : `${deg}°`} (the text is not upright)…`)
        const r = await read(deg ? rotateCanvas(img, deg) : img)
        if (!best || r.conf > best.conf) best = r
      }
      out.push({ paragraphs: best?.paragraphs ?? [], skipped: best?.skipped ?? 0 })
    }
  } finally {
    progressSink = null
    releaseWorkerLater()
  }
  if (opts.signal?.aborted) throw cancelled()
  return out
}

/** longest side of a photo given to OCR: phone photos (12 MP+) are shrunk, which makes OCR much faster */
const MAX_OCR_SIDE = 2400

/**
 * A photo as an upright canvas. Phone cameras often store the picture sideways plus a rotation tag (EXIF);
 * createImageBitmap applies that tag, Tesseract on the raw file would not (it would read sideways text).
 */
async function uprightImage(file: Blob): Promise<HTMLCanvasElement> {
  let bmp: ImageBitmap
  try { bmp = await createImageBitmap(file, { imageOrientation: 'from-image' }) } catch {
    throw new Error('Could not open this image. Try a JPG or PNG.')
  }
  const k = Math.min(1, MAX_OCR_SIDE / Math.max(bmp.width, bmp.height))
  const canvas = document.createElement('canvas')
  canvas.width = Math.round(bmp.width * k)
  canvas.height = Math.round(bmp.height * k)
  const ctx = canvas.getContext('2d')!
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(bmp, 0, 0, canvas.width, canvas.height)
  bmp.close()
  return canvas
}

/** a page reading at least this confident is accepted without trying other rotations */
const GOOD_PAGE_CONFIDENCE = 70
/** small images (screenshots, chat-compressed photos) are enlarged to about this longest side, at most 3x */
const MIN_OCR_SIDE = 1800

/**
 * Make a photo easier for Tesseract: enlarge small ones (letters need roughly 20-30 px), grey, and even out the
 * lighting (divide by a heavily blurred copy = the background), which removes shadows and a darker side.
 */
export function prepareForOcr(src: HTMLCanvasElement): HTMLCanvasElement {
  const long = Math.max(src.width, src.height)
  const k = long < MIN_OCR_SIDE ? Math.min(3, MIN_OCR_SIDE / long) : 1
  const w = Math.round(src.width * k), h = Math.round(src.height * k)
  const out = document.createElement('canvas')
  out.width = w
  out.height = h
  const ctx = out.getContext('2d', { willReadFrequently: true })!
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(src, 0, 0, w, h)
  // background = the page shrunk to ~1/24 and blown back up (a cheap, very wide blur)
  const sw = Math.max(1, Math.round(w / 24)), sh = Math.max(1, Math.round(h / 24))
  const small = document.createElement('canvas')
  small.width = sw
  small.height = sh
  const sctx = small.getContext('2d')!
  sctx.imageSmoothingQuality = 'high'
  sctx.drawImage(out, 0, 0, sw, sh)
  const bgCanvas = document.createElement('canvas')
  bgCanvas.width = w
  bgCanvas.height = h
  const bctx = bgCanvas.getContext('2d', { willReadFrequently: true })!
  bctx.imageSmoothingQuality = 'high'
  bctx.drawImage(small, 0, 0, w, h)
  const img = ctx.getImageData(0, 0, w, h)
  const bg = bctx.getImageData(0, 0, w, h).data
  const d = img.data
  for (let i = 0; i < d.length; i += 4) {
    const g = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]
    const b = 0.299 * bg[i] + 0.587 * bg[i + 1] + 0.114 * bg[i + 2]
    const v = Math.min(255, (g / Math.max(b, 1)) * 235)
    d[i] = d[i + 1] = d[i + 2] = v
  }
  ctx.putImageData(img, 0, 0)
  return out
}

/** the rotations to read, most likely first (the pixel check in orientation.ts, then the rest) */
function rotationsToTry(img: HTMLCanvasElement): (0 | 90 | 180 | 270)[] {
  const k = Math.min(1, 600 / Math.max(img.width, img.height))
  const c = document.createElement('canvas')
  c.width = Math.max(1, Math.round(img.width * k))
  c.height = Math.max(1, Math.round(img.height * k))
  const ctx = c.getContext('2d', { willReadFrequently: true })!
  ctx.drawImage(img, 0, 0, c.width, c.height)
  const rgba = ctx.getImageData(0, 0, c.width, c.height).data
  const gray = new Uint8Array(c.width * c.height)
  for (let i = 0; i < gray.length; i++) gray[i] = rgba[i * 4]   // prepareForOcr made it grey already
  const g = guessOrientation(gray, c.width, c.height)
  const first: (0 | 90 | 180 | 270)[] = g.rotate !== null ? [g.rotate]
    : g.lines === 'across' ? [0, 180] : g.lines === 'down' ? [90, 270] : [0]
  return [...first, ...([0, 90, 270, 180] as const).filter((d) => !first.includes(d))]
}

/** the canvas turned clockwise by 90, 180 or 270 degrees */
function rotateCanvas(src: HTMLCanvasElement, deg: number): HTMLCanvasElement {
  const c = document.createElement('canvas')
  const side = deg % 180 !== 0
  c.width = side ? src.height : src.width
  c.height = side ? src.width : src.height
  const ctx = c.getContext('2d')!
  ctx.translate(c.width / 2, c.height / 2)
  ctx.rotate((deg * Math.PI) / 180)
  ctx.drawImage(src, -src.width / 2, -src.height / 2)
  return c
}

/** scanned PDF: draw each page at 2x and OCR it */
async function pdfOcr(data: ArrayBuffer, opts: ExtractOptions, onProgress?: (msg: string) => void) {
  const pdfjs = await loadPdfjs()
  const pdf = await pdfjs.getDocument({ data }).promise
  const n = Math.min(pdf.numPages, MAX_OCR_PAGES)
  try {
    const pages = Array.from({ length: n }, (_, i) => async () => {
      const page = await pdf.getPage(i + 1)
      const viewport = page.getViewport({ scale: 2 })   // about 150-200 dpi for A4: good for Tesseract
      const canvas = document.createElement('canvas')
      canvas.width = Math.ceil(viewport.width)
      canvas.height = Math.ceil(viewport.height)
      await page.render({ canvas, viewport }).promise
      page.cleanup()
      return canvas
    })
    const done = await ocrPages(pages, opts, onProgress, (i) => `page ${i + 1} of ${n}${pdf.numPages > n ? ` (first ${n} of ${pdf.numPages})` : ''}`)
    return { paragraphs: done.flatMap((d) => d.paragraphs), pages: pdf.numPages, skipped: done.reduce((a, d) => a + d.skipped, 0) }
  } finally {
    await pdf.destroy()
  }
}

// ---------------------------------------------------------------- PDF

const SENTENCE_END = /[.!?:;۔؟]["')\]]?$/

async function loadPdfjs() {
  // loaded only when a PDF is opened (pdf.js is large)
  const pdfjs = await import('pdfjs-dist')
  const { default: workerUrl } = await import('pdfjs-dist/build/pdf.worker.min.mjs?url')
  pdfjs.GlobalWorkerOptions.workerSrc = workerUrl
  return pdfjs
}

async function pdfParagraphs(data: ArrayBuffer, onProgress?: (msg: string) => void) {
  const pdfjs = await loadPdfjs()
  const pdf = await pdfjs.getDocument({ data }).promise
  const paragraphs: string[] = []
  let para = ''
  const flush = () => { const p = para.replace(/\s+/g, ' ').trim(); if (p) paragraphs.push(p); para = '' }
  const join = (line: string) => {
    if (!para) { para = line; return }
    // "exam-\nple" -> "example" when the next line starts in lower case
    if (/[a-z]-$/.test(para) && /^[a-z]/.test(line)) para = para.slice(0, -1) + line
    else para += ' ' + line
  }

  for (let p = 1; p <= pdf.numPages; p++) {
    onProgress?.(`reading page ${p} of ${pdf.numPages}…`)
    const page = await pdf.getPage(p)
    const content = await page.getTextContent()
    // group text pieces into lines (a piece with hasEOL ends its line)
    const lines: { text: string; y: number; h: number }[] = []
    let text = '', y = NaN, h = 0
    for (const it of content.items) {
      if (!('str' in it)) continue
      if (Number.isNaN(y)) { y = it.transform[5]; h = it.height || Math.abs(it.transform[3]) || 10 }
      text += it.str
      if (it.hasEOL) { lines.push({ text, y, h }); text = ''; y = NaN }
    }
    if (text.trim()) lines.push({ text, y, h })
    page.cleanup()

    let prev: { y: number; h: number } | null = null
    for (const line of lines) {
      const t = line.text.replace(/\s+/g, ' ').trim()
      if (!t) { flush(); prev = null; continue }   // empty line = paragraph break
      // a bigger vertical gap than normal line spacing, or a change of font size (heading -> body text),
      // starts a new paragraph
      if (prev && (Math.abs(prev.y - line.y) > 1.7 * Math.max(prev.h, line.h)
        || Math.abs(prev.h - line.h) > 0.2 * Math.max(prev.h, line.h))) flush()
      join(t)
      prev = line
    }
    // a paragraph may continue on the next page, unless the page ended a sentence
    if (SENTENCE_END.test(para)) flush()
  }
  flush()
  const pages = pdf.numPages
  await pdf.destroy()
  return { paragraphs, pages }
}

// ---------------------------------------------------------------- DOCX

const W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'

async function docxParagraphs(data: ArrayBuffer): Promise<string[]> {
  const xml = await unzipEntry(data, 'word/document.xml')
  if (!xml) throw new Error('This does not look like a Word .docx file (word/document.xml is missing).')
  const doc = new DOMParser().parseFromString(new TextDecoder().decode(xml), 'application/xml')
  if (doc.getElementsByTagName('parsererror').length) throw new Error('Could not read the Word file (broken XML).')
  const out: string[] = []
  const paras = doc.getElementsByTagNameNS(W, 'p')
  for (let i = 0; i < paras.length; i++) {
    const p = paras[i]
    let text = ''
    const all = p.getElementsByTagNameNS(W, '*')   // document order
    for (let j = 0; j < all.length; j++) {
      const el = all[j]
      const tag = el.localName
      if (tag !== 't' && tag !== 'tab' && tag !== 'br' && tag !== 'cr') continue
      if (closestParagraph(el) !== p) continue      // text box paragraphs nested inside: counted on their own
      text += tag === 't' ? el.textContent ?? '' : ' '
    }
    const t = text.replace(/\s+/g, ' ').trim()
    if (t) out.push(t)
  }
  return out
}

function closestParagraph(el: Element): Element | null {
  let n: Element | null = el.parentElement
  while (n && !(n.localName === 'p' && n.namespaceURI === W)) n = n.parentElement
  return n
}

/** Minimal zip reader: returns one file's bytes (stored or deflate), or null if it is not in the zip. */
async function unzipEntry(buf: ArrayBuffer, wanted: string): Promise<Uint8Array | null> {
  const v = new DataView(buf)
  const u8 = new Uint8Array(buf)
  // end-of-central-directory record: last 22..65557 bytes
  let eocd = -1
  for (let i = buf.byteLength - 22; i >= Math.max(0, buf.byteLength - 65557); i--) {
    if (v.getUint32(i, true) === 0x06054b50) { eocd = i; break }
  }
  if (eocd < 0) return null
  const count = v.getUint16(eocd + 10, true)
  let at = v.getUint32(eocd + 16, true)
  const dec = new TextDecoder()
  for (let k = 0; k < count && at + 46 <= buf.byteLength; k++) {
    if (v.getUint32(at, true) !== 0x02014b50) return null
    const method = v.getUint16(at + 10, true)
    const compSize = v.getUint32(at + 20, true)
    const nameLen = v.getUint16(at + 28, true)
    const extraLen = v.getUint16(at + 30, true)
    const commentLen = v.getUint16(at + 32, true)
    const local = v.getUint32(at + 42, true)
    const name = dec.decode(u8.subarray(at + 46, at + 46 + nameLen))
    at += 46 + nameLen + extraLen + commentLen
    if (name !== wanted) continue
    if (v.getUint32(local, true) !== 0x04034b50) return null
    const start = local + 30 + v.getUint16(local + 26, true) + v.getUint16(local + 28, true)
    const raw = u8.subarray(start, start + compSize)
    if (method === 0) return raw
    if (method !== 8) throw new Error(`Unsupported zip compression (method ${method}).`)
    const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream('deflate-raw'))
    return new Uint8Array(await new Response(stream).arrayBuffer())
  }
  return null
}
