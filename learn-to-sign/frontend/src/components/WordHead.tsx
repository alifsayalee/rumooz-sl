import type { Word } from '../types'

/** The sign's word in English and Urdu, and how to say it. */
export function WordHead({ word, kicker }: { word: Word; kicker: string }) {
  return (
    <div className="word-head">
      <p className="eyebrow">{kicker}</p>
      <h1 className="word">{word.word} <span className="urdu" lang="ur" dir="rtl">{word.urdu}</span></h1>
      {word.roman_urdu && <span className="roman">{word.roman_urdu}</span>}
    </div>
  )
}
