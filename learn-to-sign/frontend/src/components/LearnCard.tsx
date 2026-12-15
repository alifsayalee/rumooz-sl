import type { Word } from '../types'
import { SignVideo } from './SignVideo'

/** First meeting with a sign: the teacher video, large, and the word in English and Urdu. */
export function LearnCard({ word, mirrored, onNext, next = 'Now you try' }: {
  word: Word; mirrored: boolean; onNext: () => void; next?: string
}) {
  return (
    <div className="panel">
      <p className="kicker">New sign</p>
      <div className="word-head">
        <h2>{word.word}</h2>
        <span className="urdu" lang="ur" dir="rtl">{word.urdu}</span>
        <SignBadge word={word} />
      </div>
      {word.roman_urdu && <span className="roman">{word.roman_urdu}</span>}
      <SignVideo src={word.video} mirrored={mirrored} available={word.video_available} />
      <p className="hint">Watch it a few times. Use Slow to see the hand shape, where the hands are, and how they move.</p>
      <button className="btn primary big" onClick={onNext}>{next}</button>
    </div>
  )
}

/**
 * How far the app's scoring of this sign is checked, from the same data as before (the tested column of
 * content/tested.csv): Verified when it passed on people the model never saw, Beta otherwise.
 */
export function SignBadge({ word }: { word: Word }) {
  if (!word.model_label) return <span className="badge watch" title="The app does not score sentences yet">Watch only</span>
  return word.tested === 'yes'
    ? <span className="badge verified" title="Scoring checked on people the model never saw">✓ Verified</span>
    : <span className="badge beta" title="Scoring not yet checked on new signers">Beta</span>
}
