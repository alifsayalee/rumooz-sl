// SPEECH: POST /api/speech      (audio in -> English text out)
// PHOTO TEXT: POST /api/ocr     (photo in -> its text, in English, out) - a Groq vision model reads the photo
// TYPED TEXT: POST /api/text   ({ text } in -> { english } out) - the text model turns typed Urdu, Roman Urdu,
//         mixed text or spelling slips into simple English; the browser signs the typed text as it is if this fails
//         GET  /api/speech/key  -> { hasKey, fromEnv }   (never returns the key itself)
//         POST /api/speech/key  { key }  -> checks the key with Groq, then saves it to frontend/.env.local
// Sends the audio to Groq's Whisper large-v3 *translation* endpoint, which turns Urdu, English
// or mixed speech into English text in one step. The Groq key stays on this server and never
// reaches the browser.
// Key: paste it in the box on the Sign player page, or put  GROQ_API_KEY=gsk_...  in
// frontend/.env.local (gitignored) yourself, or set it as an environment variable (that one wins).
// It is re-read on every request.
// Whisper's translate mode sometimes just writes Urdu down (Roman Urdu like "ye kahan pe hai", or Urdu
// script) instead of translating, mostly on short casual sentences. When the result does not look like
// English, it is sent once through a small text model (TEXT_MODEL) for the English translation.
// When the FastAPI backend exists, move this route there; the frontend only calls /api/speech.
import { loadEnv, type Plugin } from 'vite'
import fs from 'node:fs'
import path from 'node:path'
import type { IncomingMessage } from 'node:http'

const GROQ_URL = 'https://api.groq.com/openai/v1/audio/translations'
// whisper-large-v3, not -turbo: turbo is not trained for translation to English
const MODEL = 'whisper-large-v3'
const MAX_BYTES = 25 * 1024 * 1024   // Groq free-tier file limit
// context hint for Whisper (written in the output language, English)
const DEFAULT_PROMPT = 'A Pakistani speaker talking in Urdu, English, or a mix of both, translated into English.'

// fallback translation when Whisper did not translate. Groq retired the Llama 3 models in Aug 2026;
// gpt-oss-20b is Groq's recommended small replacement.
const CHAT_URL = 'https://api.groq.com/openai/v1/chat/completions'
const TEXT_MODEL = 'openai/gpt-oss-20b'
const SCRIPT_URDU = /[\u0600-\u06FF\u0750-\u077F\u0900-\u097F]/   // Urdu/Arabic script, or Hindi (Devanagari)
// common Roman Urdu words that are not also everyday English words ("main", "to", "the" left out on purpose)
const ROMAN_URDU = new Set(('hai hain ho hoon ka ki ke ko se pe par kya kahan kaise kyun kyon kab kaun kis kisi ' +
  'nahi nahin na mujhe mera meri mere tum tera teri tumhara aap apka aapka apna apni hum hamara yeh ye woh wo ' +
  'koi kuch bohat bahut acha achha accha theek thik kar karo karna karta karti raha rahi rahe tha thi thay ' +
  'gaya gayi gaye jao jana jata jati aana aaya aayi chalo abhi phir lekin aur bhi sirf wala wali yahan wahan ' +
  'kitna kitne kitni hota hoti hoga hogi sakta sakti sakte chahiye batao bata dekho suno khana pani ghar kal ' +
  'aaj subah shaam raat haan jee ji shukriya khuda hafiz assalam walaikum alaikum mein hum').split(' '))

/** true when Whisper's "translation" is really Urdu (script, or mostly Roman Urdu words) */
export function looksUntranslated(text: string): boolean {
  if (SCRIPT_URDU.test(text)) return true
  const words = text.toLowerCase().match(/[a-z']+/g) ?? []
  if (!words.length) return false
  const hits = words.filter((w) => ROMAN_URDU.has(w)).length
  return hits >= 2 || hits / words.length >= 0.34
}

const SPEECH_PROMPT = 'You translate what a Pakistani speaker said (Urdu, Roman Urdu, or Urdu mixed with English) ' +
  'into short, simple, natural English. Keep the meaning exactly; keep names as they are. ' +
  'Reply with only the English sentence, no quotes, no notes.'

// ---- typed text (POST /api/text). Everything typed in the user view goes through the text model first.
export const TYPED_MAX_CHARS = 2000
export const TYPED_PROMPT = 'You prepare typed text for a Pakistan Sign Language avatar. The text may be English, Urdu script, ' +
  'Roman Urdu, or a mix of these. Rewrite it as short, simple, natural English with exactly the same meaning: translate ' +
  'anything that is not English, fix spelling mistakes, and keep names, numbers and the order of the ideas. Do not add, ' +
  'answer or explain anything. If it is already simple, correct English, return it unchanged. ' +
  'Reply with only the English text, no quotes, no notes.'
/** output budget for a typed text: the English plus a little reasoning (gpt-oss reasons even on "low") */
export const typedTokens = (text: string) => Math.min(1500, 300 + Math.ceil(text.length / 2))

/** Urdu / Roman Urdu / mixed text -> simple English, with a small text model on Groq */
async function translateText(key: string, text: string, system = SPEECH_PROMPT, maxTokens = 400): Promise<string> {
  const body: Record<string, unknown> = {
    model: TEXT_MODEL,
    temperature: 0,
    max_completion_tokens: maxTokens,
    reasoning_effort: 'low',
    messages: [
      { role: 'system', content: system },
      { role: 'user', content: text },
    ],
  }
  const call = (b: Record<string, unknown>) =>
    fetch(CHAT_URL, { method: 'POST', headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' }, body: JSON.stringify(b) })
  let r = await call(body)
  if (r.status === 400) {   // in case this model does not take reasoning_effort
    delete body.reasoning_effort
    r = await call(body)
  }
  const data = (await r.json().catch(() => ({}))) as { choices?: { message?: { content?: string } }[]; error?: { message?: string } }
  if (!r.ok) throw Object.assign(new Error(data.error?.message ?? `Groq returned ${r.status}`), { status: r.status })
  return (data.choices?.[0]?.message?.content ?? '').trim().replace(/^["']|["']$/g, '')
}
// ---- photo text (POST /api/ocr): a Groq vision model reads the text in a photo (much better than in-browser
// Tesseract on phone photos, Urdu included). Tried in order; the next one is used when Groq no longer has a model.
const VISION_MODELS = ['qwen/qwen3.8-27b', 'qwen/qwen3.6-27b']
const MAX_IMAGE_BYTES = 8 * 1024 * 1024   // the browser shrinks photos first (src/user/photoText.ts), so this is plenty
// Free-tier keys get about 1,000 output tokens per minute on these models, and Groq refuses a request whose
// max_completion_tokens is above that, so the reply is kept to the English text only (about 650 words at most).
const OCR_MAX_TOKENS = 700
const OCR_MAX_WAIT_S = 25   // free-tier "try again in N s": wait this long at most, then give up (the browser reads it instead)
const OCR_PROMPT = 'Read all the text in this photo (a notice, page, letter, sign board, screenshot or similar). ' +
  'Reply with JSON only: {"language": "<language of the text: en, ur, mixed or other>", "english": "<the text in reading order, ' +
  'with a blank line between paragraphs and lines that belong to one sentence joined. If it is already English, copy it exactly; ' +
  'otherwise translate it into simple, natural English>"}. Leave out page numbers, logos and decoration. ' +
  'If there is no readable text, reply {"language": "", "english": ""}.'

type OcrResult = { english: string; language: string; model: string }

/** photo -> its text (and English), with a Groq vision model; throws with Groq's message on failure */
async function readPhoto(key: string, image: Buffer, type: string): Promise<OcrResult> {
  const dataUrl = `data:${type || 'image/jpeg'};base64,${image.toString('base64')}`
  let firstError: (Error & { status?: number }) | null = null
  for (const model of VISION_MODELS) {
    const body: Record<string, unknown> = {
      model,
      temperature: 0,
      max_completion_tokens: OCR_MAX_TOKENS,
      reasoning_effort: 'none',   // instruct mode: reading text needs no thinking, and it is faster
      response_format: { type: 'json_object' },
      messages: [{ role: 'user', content: [{ type: 'text', text: OCR_PROMPT }, { type: 'image_url', image_url: { url: dataUrl } }] }],
    }
    type Reply = { choices?: { message?: { content?: string } }[]; error?: { message?: string; code?: string } }
    const call = async () => {
      const r = await fetch(CHAT_URL, { method: 'POST', headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
      return { r, data: (await r.json().catch(() => ({}))) as Reply }
    }
    let { r, data } = await call()
    if (r.status === 400 && /reasoning|response_format|json/i.test(data.error?.message ?? '')) {
      // this model does not take one of the options: try once without them
      delete body.reasoning_effort
      delete body.response_format;
      ({ r, data } = await call())
    }
    if (r.status === 429) {
      // rate limit: wait as long as Groq asks (when short), then try once more
      const wait = Number(r.headers.get('retry-after')) || Number((data.error?.message ?? '').match(/try again in ([\d.]+)s/i)?.[1])
      if (wait > 0 && wait <= OCR_MAX_WAIT_S) {
        await new Promise((ok) => setTimeout(ok, Math.ceil(wait * 1000) + 250));
        ({ r, data } = await call())
      }
    }
    if (r.ok) {
      const raw = (data.choices?.[0]?.message?.content ?? '').trim()
      try {
        const j = JSON.parse(raw.replace(/^```(?:json)?\s*|\s*```$/g, '')) as Partial<OcrResult>
        return { english: String(j.english ?? '').trim(), language: String(j.language ?? ''), model }
      } catch {
        return { english: raw, language: '', model }   // not JSON: use the reply as the text
      }
    }
    const msg = data.error?.message ?? `Groq returned ${r.status}`
    const err = Object.assign(new Error(r.status === 429 ? 'the online reader is busy (Groq free-tier limit); try again in a minute' : msg), { status: r.status })
    firstError ??= err
    // try the next model only when Groq does not have this one for this key; otherwise report this error
    const gone = r.status === 404 || /model.*(not found|does not exist|decommission|deprecat)|model_not_found/i.test(`${msg} ${data.error?.code ?? ''}`)
    if (!gone) throw err
  }
  throw firstError ?? new Error('no vision model available')
}

const EXT: Record<string, string> = {
  'audio/webm': 'webm', 'video/webm': 'webm', 'audio/ogg': 'ogg', 'audio/mp4': 'mp4', 'video/mp4': 'mp4',
  'audio/x-m4a': 'm4a', 'audio/m4a': 'm4a', 'audio/mpeg': 'mp3', 'audio/wav': 'wav', 'audio/x-wav': 'wav',
  'audio/flac': 'flac',
}

async function readBody(req: IncomingMessage, limit: number): Promise<Buffer | null> {
  const chunks: Buffer[] = []
  let size = 0
  for await (const c of req) {
    size += (c as Buffer).length
    if (size > limit) return null
    chunks.push(c as Buffer)
  }
  return Buffer.concat(chunks)
}

/** Writes GROQ_API_KEY into .env.local, keeping any other lines already there. */
function saveKey(file: string, key: string) {
  const old = fs.existsSync(file) ? fs.readFileSync(file, 'utf-8') : ''
  const line = `GROQ_API_KEY=${key}`
  const next = /^GROQ_API_KEY=.*$/m.test(old)
    ? old.replace(/^GROQ_API_KEY=.*$/m, line)
    : `${old}${old && !old.endsWith('\n') ? '\n' : ''}${line}\n`
  fs.writeFileSync(file, next, 'utf-8')
}

export function speechApi(): Plugin {
  let envDir = process.cwd()
  let mode = 'development'
  return {
    name: 'speech-to-english',
    configResolved(c) {
      envDir = typeof c.envDir === 'string' ? c.envDir : c.root
      mode = c.mode
    },
    configureServer(server) {
      const currentKey = () => process.env.GROQ_API_KEY || loadEnv(mode, envDir, 'GROQ_').GROQ_API_KEY || ''
      const json = (res: import('node:http').ServerResponse, status: number, body: object) => {
        res.statusCode = status
        res.setHeader('Content-Type', 'application/json; charset=utf-8')
        res.end(JSON.stringify(body))
      }

      // photo -> text (src/user/UserView.tsx). Body: the image bytes (JPEG/PNG/WebP), Content-Type set.
      server.middlewares.use('/api/ocr', async (req, res) => {
        if (req.method !== 'POST') return json(res, 405, { error: 'POST the image to this URL' })
        const key = currentKey()
        if (!key) return json(res, 401, { error: 'No Groq API key yet', needKey: true })
        let image: Buffer | null
        try { image = await readBody(req, MAX_IMAGE_BYTES) } catch { return json(res, 400, { error: 'Could not read the image upload' }) }
        if (image === null) return json(res, 413, { error: 'Image is over 8 MB' })
        if (!image.length) return json(res, 400, { error: 'No image received' })
        const type = (req.headers['content-type'] ?? '').split(';')[0].trim().toLowerCase()
        if (!/^image\/(jpeg|png|webp)$/.test(type)) return json(res, 415, { error: 'Send a JPEG, PNG or WebP image' })
        try {
          json(res, 200, await readPhoto(key, image, type))
        } catch (e) {
          const status = (e as { status?: number }).status
          if (status === 401) return json(res, 401, { error: 'Groq rejected the saved API key', needKey: true })
          json(res, status && status >= 400 && status < 600 ? status : 502, { error: (e as Error).message })
        }
      })

      // typed text -> simple English (src/user/typedText.ts). Body: JSON { text }. Errors come back at once (no waiting
      // on Groq's rate limit), because the browser then signs the typed text as it is.
      server.middlewares.use('/api/text', async (req, res) => {
        if (req.method !== 'POST') return json(res, 405, { error: 'POST { "text": "..." } to this URL' })
        const key = currentKey()
        if (!key) return json(res, 401, { error: 'No Groq API key yet', needKey: true })
        let raw: Buffer | null
        try { raw = await readBody(req, 64 * 1024) } catch { return json(res, 400, { error: 'Could not read the text' }) }
        if (raw === null) return json(res, 413, { error: `Text is over ${TYPED_MAX_CHARS} characters` })
        let text = ''
        try { text = String(JSON.parse(raw.toString('utf-8') || '{}').text ?? '').trim() } catch { return json(res, 400, { error: 'Send JSON: { "text": "..." }' }) }
        if (!text) return json(res, 400, { error: 'No text received' })
        if (text.length > TYPED_MAX_CHARS) return json(res, 413, { error: `Text is over ${TYPED_MAX_CHARS} characters` })
        try {
          const english = await translateText(key, text, TYPED_PROMPT, typedTokens(text))
          if (!english) return json(res, 502, { error: 'Groq returned no text' })
          json(res, 200, { english, original: text, model: TEXT_MODEL })
        } catch (e) {
          const status = (e as { status?: number }).status
          if (status === 401) return json(res, 401, { error: 'Groq rejected the saved API key', needKey: true })
          json(res, status && status >= 400 && status < 600 ? status : 502, { error: status ? (e as Error).message : `Could not reach Groq: ${(e as Error).message}` })
        }
      })

      // must be registered before '/api/speech', which would also match '/api/speech/key'
      server.middlewares.use('/api/speech/key', async (req, res) => {
        if (req.method === 'GET') return json(res, 200, { hasKey: !!currentKey(), fromEnv: !!process.env.GROQ_API_KEY })
        if (req.method !== 'POST') return json(res, 405, { error: 'GET or POST' })
        if (process.env.GROQ_API_KEY) {
          return json(res, 409, { error: 'GROQ_API_KEY is set as an environment variable, which overrides the saved key - change it there' })
        }
        let key = ''
        try {
          const body = await readBody(req, 10_000)
          key = String(JSON.parse(body?.toString('utf-8') || '{}').key ?? '').trim()
        } catch { /* handled below */ }
        if (!/^[A-Za-z0-9_\-]{20,200}$/.test(key)) return json(res, 400, { error: 'That does not look like a Groq API key (they start with gsk_)' })
        // check the key before saving it
        try {
          const r = await fetch('https://api.groq.com/openai/v1/models', { headers: { Authorization: `Bearer ${key}` } })
          if (r.status === 401 || r.status === 403) return json(res, 400, { error: 'Groq rejected this key - copy it again from console.groq.com/keys' })
          if (!r.ok) return json(res, 502, { error: `Groq returned ${r.status} while checking the key - try again` })
        } catch (e) {
          return json(res, 502, { error: `Could not reach Groq to check the key: ${(e as Error).message}` })
        }
        try {
          saveKey(path.join(envDir, '.env.local'), key)
        } catch (e) {
          return json(res, 500, { error: `Key is valid but could not be saved: ${(e as Error).message}` })
        }
        json(res, 200, { hasKey: true })
      })

      server.middlewares.use('/api/speech', async (req, res) => {
        const send = (status: number, body: object) => {
          if (res.headersSent) return
          res.statusCode = status
          res.setHeader('Content-Type', 'application/json; charset=utf-8')
          res.end(JSON.stringify(body))
        }
        if (req.method !== 'POST') return send(405, { error: 'POST the audio to this URL' })
        const key = currentKey()
        if (!key) return send(401, { error: 'No Groq API key yet - add it above', needKey: true })

        const chunks: Buffer[] = []
        let size = 0
        try {
          for await (const c of req) {
            size += (c as Buffer).length
            if (size > MAX_BYTES) return send(413, { error: 'Audio is over 25 MB - record a shorter clip' })
            chunks.push(c as Buffer)
          }
        } catch {
          return send(400, { error: 'Could not read the audio upload' })
        }
        if (!size) return send(400, { error: 'No audio received' })

        const q = new URL(req.url ?? '/', 'http://local').searchParams
        const type = (req.headers['content-type'] ?? '').split(';')[0].trim().toLowerCase()
        // Groq picks the decoder from the file name, so the extension must match the audio
        const filename = q.get('filename') || `speech.${EXT[type] ?? 'webm'}`
        const buf = Buffer.concat(chunks)
        const form = new FormData()
        form.append('file', new Blob([new Uint8Array(buf)], { type: type || 'application/octet-stream' }), filename)
        form.append('model', MODEL)
        form.append('response_format', 'json')
        form.append('temperature', '0')
        form.append('prompt', q.get('prompt') || DEFAULT_PROMPT)

        try {
          const r = await fetch(GROQ_URL, { method: 'POST', headers: { Authorization: `Bearer ${key}` }, body: form })
          const data = (await r.json().catch(() => ({}))) as { text?: string; error?: { message?: string } }
          if (!r.ok) {
            const msg = data.error?.message ?? `Groq returned ${r.status}`
            return r.status === 401
              ? send(401, { error: `Groq rejected the saved API key (${msg}) - add a new one above`, needKey: true })
              : send(r.status, { error: msg })
          }
          const heard = (data.text ?? '').trim()
          if (heard && looksUntranslated(heard)) {
            try {
              const english = await translateText(key, heard)
              if (english) return send(200, { text: english, original: heard, model: MODEL, translatedBy: TEXT_MODEL })
            } catch (e) {
              // fall through with Whisper's text, and say why
              return send(200, { text: heard, model: MODEL, warning: `Not translated to English (${(e as Error).message})` })
            }
          }
          send(200, { text: heard, model: MODEL })
        } catch (e) {
          send(502, { error: `Could not reach Groq: ${(e as Error).message}` })
        }
      })
    },
  }
}
