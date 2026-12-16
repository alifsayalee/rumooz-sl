import { useMemo, useRef, useState } from 'react'
import type { Word } from '../types'
import { SignPractice, type Practice } from './SignPractice'
import { UI } from '../lib/pictures'
import { Bar } from './Bar'
import { Pic } from './Pic'
import { Teacher } from './Teacher'
import { WordHead } from './WordHead'

function shuffle<T>(xs: T[]): T[] {
  const a = [...xs]
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[a[i], a[j]] = [a[j], a[i]]
  }
  return a
}

/**
 * End of the lesson: each sign once more, from memory, in a new order. The learner sees only the word.
 * A graded word is signed to the camera and gets its verdict (the teacher is shown after the try);
 * any other word is signed to oneself, then the teacher is shown and the learner says if it was right.
 */
export function Recall({ words, practice, onResult, onDone }: {
  words: Word[]; practice: Practice; onResult: (gloss: string, verdict: string) => void
  onDone: (right: number, total: number) => void
}) {
  const order = useMemo(() => shuffle(words), [words])
  const [i, setI] = useState(0)
  const right = useRef(0)
  const last = useRef('')
  const w = order[i]
  const next = () => {
    if (last.current === 'pass') right.current += 1
    last.current = ''
    if (i + 1 < order.length) setI(i + 1)
    else onDone(right.current, order.length)
  }
  const result = (v: string) => { last.current = v; onResult(w.gloss, v) }
  if (w.graded) {
    return <SignPractice key={w.gloss} word={w} practice={practice} fromMemory onResult={result} onNext={next} />
  }
  return <SelfCheck key={w.gloss} word={w} mirrored={practice.mirrored} onResult={result} onNext={next} />
}

function SelfCheck({ word, mirrored, onResult, onNext }: {
  word: Word; mirrored: boolean; onResult: (v: string) => void; onNext: () => void
}) {
  const [shown, setShown] = useState(false)
  const rate = (v: string) => { onResult(v); onNext() }
  return (
    <div className="sign-screen">
      <WordHead word={word} kicker="Sign it from memory" />
      <div className="duo single">
        <figure>
          {shown
            ? <Teacher word={word} mirrored={mirrored} />
            : <div className="memory-card"><Pic word={word.word} size={120} /><p>Sign it to yourself, then check with the teacher.</p></div>}
        </figure>
      </div>
      {shown
        ? <Bar tone="info">
            <div className="verdict"><span className="v-icon"><Pic code={UI.think} size={30} /></span>
              <div><h2>Did you remember it?</h2><p>Be honest: it decides when this sign comes back.</p></div></div>
            <div className="bar-actions">
              <button className="btn ghost" onClick={() => rate('try_again')}>Not yet</button>
              <button className="btn blue big" onClick={() => rate('pass')}>I got it</button>
            </div>
          </Bar>
        : <Bar><button className="btn ghost" onClick={onNext}>Skip</button><span /><button className="btn green big" onClick={() => setShown(true)}>Show the teacher</button></Bar>}
    </div>
  )
}
