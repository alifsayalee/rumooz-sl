import type { Word } from '../types'
import { SignVideo } from './SignVideo'

/** First meeting with a sign: the video, the word in English and Urdu, and what it was checked on. */
export function LearnCard({ word, mirrored, onNext, next = 'Now you try' }: {
  word: Word; mirrored: boolean; onNext: () => void; next?: string
}) {
  return (
    <div className="learn">
      <div className="word-head">
        <h2>{word.word}</h2>
        <span className="urdu" lang="ur" dir="rtl">{word.urdu}</span>
        {word.roman_urdu && <span className="roman">{word.roman_urdu}</span>}
      </div>
      <SignVideo src={word.video} mirrored={mirrored} available={word.video_available} />
      <p className="hint">Watch it a few times. Use <b>Slow</b> to see the hand shape, where the hands are, and how they move.</p>
      <WordFacts word={word} />
      <button className="primary big" onClick={onNext}>{next}</button>
    </div>
  )
}

/** Plain facts about how far this sign is checked, so nobody takes more from the app than it can give. */
export function WordFacts({ word }: { word: Word }) {
  if (!word.model_label) return <p className="facts">Watch only: the app does not score sentences yet.</p>
  const facts = [
    word.in_unseen_people_test ? 'recognised on new signers in the team test' : 'not yet checked on new signers',
    word.tested === 'yes' ? 'checked with our own recordings' : 'not yet checked with our own recordings',
  ]
  return <p className="facts">This sign: {facts.join('; ')}.</p>
}
