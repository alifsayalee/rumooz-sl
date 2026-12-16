import type { Course, Lesson, Unit } from '../types'

/** The course as numbered levels, like a game: each lesson is a level; a level opens when the one before it is done. */
export interface Level { n: number; lesson: Lesson; chapter: number; unit: Unit }

export function levels(course: Course): Level[] {
  const out: Level[] = []
  course.units.forEach((unit, c) => unit.lessons.forEach(lesson => out.push({ n: out.length + 1, lesson, chapter: c, unit })))
  return out
}

/** Level index i is open when it is the first, it is done, or the level before it is done. */
export function isOpen(all: Level[], i: number, done: string[]): boolean {
  return i === 0 || done.includes(all[i].lesson.id) || done.includes(all[i - 1].lesson.id)
}

/** The first level not done yet (the one to play next); after the last, the last. */
export function current(all: Level[], done: string[]): Level | undefined {
  return all.find(l => !done.includes(l.lesson.id)) ?? all[all.length - 1]
}
