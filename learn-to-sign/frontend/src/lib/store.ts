/** What the learner has done, saved in this browser only (localStorage). Nothing is sent anywhere. */
import type { Deck } from './review'

const KEY = 'rumooz-learning-v1'

export interface Progress { deck: Deck; lessonsDone: string[] }

export function load(): Progress {
  try {
    const raw = localStorage.getItem(KEY)
    if (raw) return JSON.parse(raw) as Progress
  } catch { /* a broken entry starts fresh */ }
  return { deck: {}, lessonsDone: [] }
}

export function save(p: Progress): void {
  localStorage.setItem(KEY, JSON.stringify(p))
}
