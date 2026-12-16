/**
 * Typed text -> simple English, through Groq, before it is signed (user view, FR-17).
 * The server route is POST /api/text (vite.speech.ts, same Groq key as speech and photos): it translates Urdu,
 * Roman Urdu and mixed text and fixes spelling slips. Any failure (no key, offline, Groq busy or slower than
 * TIMEOUT_MS, empty reply) gives english = null plus a short reason for the user, and the caller signs the typed
 * text as it is (the earlier behaviour).
 * No React here, so the same helper can move to the mobile app.
 */
export const TIMEOUT_MS = 5000
const CACHE_MAX = 200
/** after the server says there is no Groq key, skip Groq for this long (no failing call, and no console error, on every Sign) */
export const NO_KEY_PAUSE_MS = 60_000
const cache = new Map<string, string>()
let skipUntil = 0

export type TypedResult = { english: string | null; why: string }

/** why Groq was not used, in words for the user */
function reason(status: number): string {
  if (status === 401) return 'no Groq key yet (add it under Testing)'
  if (status === 404) return 'the online translator is not running: restart the app (npm run dev)'
  if (status === 429) return 'Groq is busy (free-tier limit); try again in a minute'
  return `Groq answered with an error (${status})`
}

export async function typedToEnglish(text: string, fetchFn: typeof fetch = fetch, timeoutMs = TIMEOUT_MS): Promise<TypedResult> {
  const typed = text.trim()
  if (!typed) return { english: null, why: '' }
  const hit = cache.get(typed)
  if (hit !== undefined) return { english: hit, why: '' }
  if (Date.now() < skipUntil) return { english: null, why: reason(401) }
  const ctl = new AbortController()
  const timer = setTimeout(() => ctl.abort(), timeoutMs)
  try {
    const r = await fetchFn('/api/text', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: typed }), signal: ctl.signal,
    })
    if (!r.ok) {
      if (r.status === 401) skipUntil = Date.now() + NO_KEY_PAUSE_MS   // no key, or a rejected one
      return { english: null, why: reason(r.status) }
    }
    const english = String(((await r.json()) as { english?: unknown }).english ?? '').trim()
    if (!english) return { english: null, why: 'Groq sent back no text' }
    if (cache.size >= CACHE_MAX) cache.delete(cache.keys().next().value as string)
    cache.set(typed, english)
    return { english, why: '' }
  } catch {
    return { english: null, why: ctl.signal.aborted ? `Groq did not answer within ${timeoutMs / 1000} s` : 'could not reach the online translator' }
  } finally {
    clearTimeout(timer)
  }
}

/** for tests */
export function clearTypedCache() { cache.clear(); skipUntil = 0 }
