import type { Course, Status, TryResult } from './types'

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) throw new Error(`${r.status}: ${await r.text()}`)
  return r.json() as Promise<T>
}

export const getCourse = () => fetch('/api/course').then(json<Course>)
export const getStatus = () => fetch('/api/status').then(json<Status>)

/** In a test recording session the page is opened with ?test=sign or ?test=non_sign (learn-to-sign/README.md). */
export function testSession(): string | null {
  const t = new URLSearchParams(window.location.search).get('test')
  return t === 'sign' || t === 'non_sign' ? t : null
}

/** Model details (top answers, checks, timing) are for the team only: shown in a test session or with ?examiner. */
export function examinerMode(): boolean {
  const q = new URLSearchParams(window.location.search)
  return testSession() !== null || q.has('examiner')
}

/** In a test session, who is signing (?person=wania): results are reported per person, never pooled blindly. */
export function testPerson(): string {
  return (new URLSearchParams(window.location.search).get('person') ?? '').replace(/[^A-Za-z0-9_-]/g, '').slice(0, 30)
}

/** Sends one recorded try. The server keeps only the points, never the video. */
export function sendTry(gloss: string, video: Blob): Promise<TryResult> {
  const form = new FormData()
  form.append('gloss', gloss)
  form.append('session', testSession() ?? 'learn')
  if (testSession()) form.append('person', testPerson())
  form.append('video', video, video.type.includes('mp4') ? 'try.mp4' : 'try.webm')
  return fetch('/api/try', { method: 'POST', body: form }).then(json<TryResult>)
}

/** Sign to text: one recorded sign -> the word (Ali's model over all 6,420 signs, with the app's checks). */
export interface Recognised {
  verdict: 'word' | 'not_sure' | 'no_sign' | 'no_model' | 'error'
  word: string; urdu: string; message: string
  top: [string, number, string, string][]          // label, share %, word to show, Urdu
}
export async function recognise(video: Blob): Promise<Recognised> {
  const form = new FormData()
  form.append('video', video, video.type.includes('mp4') ? 'try.mp4' : 'try.webm')
  const r = await fetch('/api/recognise', { method: 'POST', body: form })
  if (!r.ok) throw new Error(`server said ${r.status}`)
  return r.json()
}

/** Ali's demo words: whether this app has the reference video, and the word's page in the PSL dictionary. */
export interface TryWord { word: string; video: boolean; url: string }
export const getTryWords = () => fetch('/api/recognise/words').then(r => (r.ok ? r.json() : [])) as Promise<TryWord[]>
