import type { Word } from '../types'
import { Teacher } from './Teacher'

/** First meeting with a sign: the teacher, large, and the word in English and Urdu. */
export function LearnCard({ word, mirrored, onNext, next = 'Now you try' }: {
  word: Word; mirrored: boolean; onNext: () => void; next?: string
}) {
  return (
    <div className="panel">
      <p className="kicker">New sign</p>
      <div className="word-head">
        <h2>{word.word}</h2>
        <span className="urdu" lang="ur" dir="rtl">{word.urdu}</span>
      </div>
      {word.roman_urdu && <span className="roman">{word.roman_urdu}</span>}
      <Teacher word={word} mirrored={mirrored} />
      <p className="hint">Watch it a few times. Slow shows the hand shape and how the hands move.</p>
      <button className="btn primary big" onClick={onNext}>{next}</button>
    </div>
  )
}
