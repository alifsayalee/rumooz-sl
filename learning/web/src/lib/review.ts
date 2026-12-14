/**
 * Spaced review (Leitner boxes), kept in the browser.
 *
 * Every sign the learner has signed sits in a box from 1 to 5. A pass moves it up one box, a "try again"
 * sends it back to box 1. A sign in box b comes back for review after GAP_DAYS[b] days, so signs the learner
 * gets wrong come back soon and signs they know come back rarely. "Not sure" and "no sign" change nothing:
 * the app could not tell, so it does not punish or reward.
 */
export const GAP_DAYS = [0, 0, 1, 3, 7, 16]   // index = box (box 0 unused)
const DAY = 24 * 60 * 60 * 1000

export interface Card { box: number; due: number; passes: number; tries: number }
export type Deck = Record<string, Card>

export function record(deck: Deck, gloss: string, verdict: string, now: number): Deck {
  const old = deck[gloss] ?? { box: 1, due: now, passes: 0, tries: 0 }
  if (verdict !== 'pass' && verdict !== 'try_again') return deck
  const box = verdict === 'pass' ? Math.min(5, old.box + (old.tries ? 1 : 0)) : 1
  const card: Card = {
    box,
    due: now + GAP_DAYS[box] * DAY,
    passes: old.passes + (verdict === 'pass' ? 1 : 0),
    tries: old.tries + 1,
  }
  return { ...deck, [gloss]: card }
}

/** Signs due for review, most overdue first. */
export function due(deck: Deck, now: number): string[] {
  return Object.entries(deck)
    .filter(([, c]) => c.tries > 0 && c.due <= now)
    .sort((a, b) => a[1].due - b[1].due)
    .map(([g]) => g)
}
