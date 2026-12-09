// SPEECH: POST /api/speech      (audio in -> English text out)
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

/** Urdu / Roman Urdu / mixed text -> simple English, with a small text model on Groq */
async function translateText(key: string, text: string): Promise<string> {
  const body: Record<string, unknown> = {
    model: TEXT_MODEL,
    temperature: 0,
    max_completion_tokens: 400,
    reasoning_effort: 'low',
    messages: [
      { role: 'system', content: 'You translate what a Pakistani speaker said (Urdu, Roman Urdu, or Urdu mixed with English) ' +
        'into short, simple, natural English. Keep the meaning exactly; keep names as they are. ' +
        'Reply with only the English sentence, no quotes, no notes.' },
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
  if (!r.ok) throw new Error(data.error?.message ?? `Groq returned ${r.status}`)
  return (data.choices?.[0]?.message?.content ?? '').trim().replace(/^["']|["']$/g, '')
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
