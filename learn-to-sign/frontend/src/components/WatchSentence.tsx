import { useState } from 'react'
import type { Word } from '../types'
import { SignBadge } from './LearnCard'
import { SignVideo } from './SignVideo'

/** A short sentence to watch and understand (not scored). The meaning is shown when the learner asks. */
export function WatchSentence({ sentence, mirrored, onNext }: { sentence: Word; mirrored: boolean; onNext: () => void }) {
  const [shown, setShown] = useState(false)
  return (
    <div className="panel">
      <p className="kicker">Watch a sentence</p>
      <SignBadge word={sentence} />
      <p className="hint">You know some of these signs now. Watch, guess the meaning, then check.</p>
      <SignVideo src={sentence.video} mirrored={mirrored} available={sentence.video_available} />
      {shown
        ? <p className="meaning">{sentence.word} <span className="urdu" lang="ur" dir="rtl">{sentence.urdu}</span></p>
        : <button className="btn" onClick={() => setShown(true)}>Show the meaning</button>}
      <button className="btn primary big" onClick={onNext}>Continue</button>
    </div>
  )
}
