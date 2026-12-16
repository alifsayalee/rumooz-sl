import { useState } from 'react'
import type { Word } from '../types'
import { UI } from '../lib/pictures'
import { Bar } from './Bar'
import { Pic } from './Pic'
import { SignVideo } from './SignVideo'

/** A short sentence to watch and understand (not scored). The meaning is shown when the learner asks. */
export function WatchSentence({ sentence, mirrored, onNext }: { sentence: Word; mirrored: boolean; onNext: () => void }) {
  const [shown, setShown] = useState(false)
  return (
    <div className="sign-screen">
      <div className="word-head">
        <Pic code={UI.eyes} size={88} className="word-pic" />
        <div>
          <p className="kicker">Watch a sentence</p>
          <h1 className="word">What is the teacher saying?</h1>
          <span className="roman">You know some of these signs now.</span>
        </div>
      </div>
      <div className="duo single"><figure><SignVideo src={sentence.video} mirrored={mirrored} available={sentence.video_available} /></figure></div>
      {shown
        ? <Bar tone="good">
            <div className="verdict"><span className="v-icon"><Pic code={UI.check} size={30} /></span>
              <div><h2>{sentence.word}</h2><p className="urdu" lang="ur" dir="rtl">{sentence.urdu}</p></div></div>
            <div className="bar-actions"><button className="btn green big" onClick={onNext}>Continue</button></div>
          </Bar>
        : <Bar><button className="btn ghost" onClick={onNext}>Skip</button><span /><button className="btn blue big" onClick={() => setShown(true)}>Show the meaning</button></Bar>}
    </div>
  )
}
