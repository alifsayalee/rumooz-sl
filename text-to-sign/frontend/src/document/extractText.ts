/**
 * Uploaded document -> plain text paragraphs, entirely in the browser (nothing is sent to a server).
 *  - .txt / .md : read as UTF-8; blank lines separate paragraphs
 *  - .pdf       : pdf.js text layer; lines are joined back into paragraphs by their vertical spacing
 *  - .docx      : word/document.xml read straight from the zip (no extra library)
 * Scanned PDFs (pictures of text) have no text layer: they come back empty (OCR is not supported).
 * Old binary .doc files are not supported: save them as .docx first.
 */
export interface ExtractedDoc {
  name: string
  kind: 'pdf' | 'docx' | 'text'
  paragraphs: string[]
  pages?: number
}

export const ACCEPT = '.pdf,.docx,.txt,.md,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain'
export const MAX_BYTES = 25 * 1024 * 1024

export async function extractText(file: File, onProgress?: (msg: string) => void): Promise<ExtractedDoc> {
  const name = file.name
  const ext = name.toLowerCase().split('.').pop() ?? ''
  if (file.size > MAX_BYTES) throw new Error(`File is too big (${(file.size / 1e6).toFixed(1)} MB, limit ${MAX_BYTES / 1e6} MB).`)
  if (ext === 'pdf' || file.type === 'application/pdf') {
    const { paragraphs, pages } = await pdfParagraphs(await file.arrayBuffer(), onProgress)
    return { name, kind: 'pdf', paragraphs, pages }
  }
  if (ext === 'docx') return { name, kind: 'docx', paragraphs: await docxParagraphs(await file.arrayBuffer()) }
  if (ext === 'doc') throw new Error('Old Word .doc files are not supported. Open it in Word and "Save as" .docx, then upload that.')
  if (ext === 'txt' || ext === 'md' || file.type.startsWith('text/')) return { name, kind: 'text', paragraphs: textParagraphs(await file.text()) }
  throw new Error(`Unsupported file type ".${ext}". Upload a PDF, a Word .docx or a .txt file.`)
}

/** pasted or .txt text: blank lines separate paragraphs, single line breaks are joined */
export function textParagraphs(text: string): string[] {
  return text
    .replace(/\r\n?/g, '\n')
    .split(/\n\s*\n/)
    .map((p) => p.replace(/\s*\n\s*/g, ' ').replace(/\s+/g, ' ').trim())
    .filter(Boolean)
}

// ---------------------------------------------------------------- PDF

const SENTENCE_END = /[.!?:;۔؟]["')\]]?$/

async function pdfParagraphs(data: ArrayBuffer, onProgress?: (msg: string) => void) {
  // loaded only when a PDF is opened (pdf.js is large)
  const pdfjs = await import('pdfjs-dist')
  const { default: workerUrl } = await import('pdfjs-dist/build/pdf.worker.min.mjs?url')
  pdfjs.GlobalWorkerOptions.workerSrc = workerUrl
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
  await pdf.destroy()
  return { paragraphs, pages: pdf.numPages }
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
