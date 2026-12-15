import { useMemo, useState } from 'react'
import type { Word } from '../types'
import { SignVideo } from './SignVideo'

function shuffle<T>(xs: T[]): T[] {
  const a = [...xs]
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[a[i], a[j]] = [a[j], a[i]]
  }
  return a
}

/** Understanding check (no camera): watch a sign, pick its meaning from four. */
export function Quiz({ words, pool, mirrored, onDone }: {
  words: Word[]; pool: Word[]; mirrored: boolean; onDone: (right: number) => void
}) {
  const order = useMemo(() => shuffle(words), [words])
  const [i, setI] = useState(0)
  const [picked, setPicked] = useState<string | null>(null)
  const [right, setRight] = useState(0)
  const w = order[i]
  const options = useMemo(() => {
    const others = shuffle([...words, ...pool].filter(x => x.word !== w.word))
    const unique = [...new Map(others.map(x => [x.word, x])).values()].slice(0, 3)
    return shuffle([w, ...unique])
  }, [w, words, pool])

  function pick(x: Word) {
    if (picked) return
    setPicked(x.word)
    if (x.word === w.word) setRight(right + 1)
  }

  function next() {
    if (i + 1 < order.length) { setI(i + 1); setPicked(null) }
    else onDone(right)
  }

  return (
    <div className="panel">
      <p className="kicker">Quiz <span className="count">{i + 1} of {order.length}</span></p>
      <h2>What does this sign mean?</h2>
      <SignVideo src={w.video} mirrored={mirrored} available={w.video_available} />
      <div className="options">
        {options.map(x => (
          <button key={x.gloss} onClick={() => pick(x)}
            className={picked ? (x.word === w.word ? 'right' : x.word === picked ? 'wrong' : '') : ''}>
            <span>{x.word}</span> <span className="urdu" lang="ur" dir="rtl">{x.urdu}</span>
          </button>
        ))}
      </div>
      {picked && <button className="btn primary big" onClick={next}>{i + 1 < order.length ? 'Next' : 'Finish'}</button>}
    </div>
  )
}
