import { useState } from 'react'
import type { Word } from '../types'
import { Bar } from './Bar'
import { SignVideo } from './SignVideo'

/** A short sentence to watch and understand (not scored). The meaning is shown when the learner asks. */
export function WatchSentence({ sentence, mirrored, onNext }: { sentence: Word; mirrored: boolean; onNext: () => void }) {
  const [shown, setShown] = useState(false)
  return (
    <div className="sign-screen">
      <div className="word-head">
        <p className="eyebrow">Watch a sentence</p>
        <h1 className="word">What is the signer saying?</h1>
      </div>
      <div className="duo single"><figure><SignVideo src={sentence.video} mirrored={mirrored} available={sentence.video_available} /></figure></div>
      {shown
        ? <Bar tone="good">
            <div className="verdict"><div><h2>{sentence.word}</h2><p className="urdu" lang="ur" dir="rtl">{sentence.urdu}</p></div></div>
            <div className="bar-actions"><button className="pill big" onClick={onNext}>Continue</button></div>
          </Bar>
        : <Bar><button className="text-btn" onClick={onNext}>Skip</button><span /><button className="pill big" onClick={() => setShown(true)}>Show the meaning</button></Bar>}
    </div>
  )
}
