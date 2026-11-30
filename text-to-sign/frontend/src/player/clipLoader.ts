import type { Clip, ClipIndex } from './types'

/** fetch JSON; null if the file is missing (the Vite dev server answers missing files with index.html, status 200) */
async function getJson<T>(url: string, init?: RequestInit): Promise<{ data: T | null; status: number }> {
  const r = await fetch(url, init)
  if (!r.ok || !(r.headers.get('content-type') ?? '').includes('json')) return { data: null, status: r.ok ? 404 : r.status }
  return { data: (await r.json()) as T, status: r.status }
}

/**
 * Fetches clips from the backend (for now: the Vite dev server serving data/clips) and caches them.
 * Optional fallbackUrl: used when baseUrl has no clips (e.g. avatar-specific clips not built yet).
 */
export class ClipLoader {
  private cache = new Map<string, Promise<Clip>>()
  /** true once the fallback folder is in use */
  usingFallback = false

  constructor(private baseUrl = '/clips', private fallbackUrl?: string) {}

  private get url() { return this.usingFallback && this.fallbackUrl ? this.fallbackUrl : this.baseUrl }

  async index(): Promise<ClipIndex> {
    let r = await getJson<ClipIndex>(`${this.url}/clips_index.json`, { cache: 'no-cache' })
    if (!r.data && this.fallbackUrl && !this.usingFallback) {
      this.usingFallback = true
      this.cache.clear()
      r = await getJson<ClipIndex>(`${this.url}/clips_index.json`, { cache: 'no-cache' })
    }
    if (!r.data) throw new Error(`clips_index.json not found (${r.status}) - run the backend pipeline first`)
    return r.data
  }

  clip(file: string): Promise<Clip> {
    let p = this.cache.get(file)
    if (!p) {
      const get = async (base: string) => {
        const r = await getJson<Clip>(`${base}/${file}`)
        if (!r.data) throw new Error(`clip ${file}: HTTP ${r.status}`)
        return r.data
      }
      p = get(this.url)
      if (this.fallbackUrl && !this.usingFallback) p = p.catch(() => get(this.fallbackUrl!))
      p.catch(() => this.cache.delete(file))
      this.cache.set(file, p)
    }
    return p
  }
}
