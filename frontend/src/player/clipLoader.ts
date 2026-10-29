import type { Clip, ClipIndex } from './types'

/** Fetches clips from the backend (for now: the Vite dev server serving data/clips) and caches them. */
export class ClipLoader {
  private cache = new Map<string, Promise<Clip>>()

  constructor(private baseUrl = '/clips') {}

  async index(): Promise<ClipIndex> {
    const r = await fetch(`${this.baseUrl}/clips_index.json`, { cache: 'no-cache' })
    if (!r.ok) throw new Error(`clips_index.json not found (${r.status}) - run the backend pipeline first`)
    return r.json()
  }

  clip(file: string): Promise<Clip> {
    let p = this.cache.get(file)
    if (!p) {
      p = fetch(`${this.baseUrl}/${file}`).then((r) => {
        if (!r.ok) throw new Error(`clip ${file}: HTTP ${r.status}`)
        return r.json() as Promise<Clip>
      })
      p.catch(() => this.cache.delete(file))
      this.cache.set(file, p)
    }
    return p
  }
}
