import { useEffect, useState } from 'react'
import { Band } from './Peep'

const TEXT_TO_SIGN = `${window.location.protocol}//${window.location.hostname}:5173/`

/** Rumooz: the three parts of the project in one place. Each card opens one module as it is. */
export function Dashboard() {
  const [avatarUp, setAvatarUp] = useState<boolean | null>(null)
  useEffect(() => {                       // is Waleed's text-to-sign page running? (start_rumooz.bat starts it)
    fetch(TEXT_TO_SIGN, { mode: 'no-cors' }).then(() => setAvatarUp(true)).catch(() => setAvatarUp(false))
  }, [])
  return (
    <div className="app">
      <header className="top"><span className="wordmark">Rumooz</span></header>
      <section className="welcome dash">
        <Band height={190} />
        <h1>Pakistan Sign Language, three ways</h1>
        <p className="lead">Sign to your camera and read the word, type a sentence and watch it signed, or learn to sign yourself.</p>
        <div className="modules">
          <a className="module sky" href="/sign-to-text">
            <span className="module-n">1</span>
            <b>Sign to text</b>
            <span>Sign a word to your camera; Rumooz says which word it was.</span>
            <span className="module-go">Open</span>
          </a>
          <a className={`module mint ${avatarUp === false ? 'off' : ''}`} href={TEXT_TO_SIGN}>
            <span className="module-n">2</span>
            <b>Text to sign</b>
            <span>Type or say a sentence; the avatar signs it in PSL.</span>
            <span className="module-go">{avatarUp === false ? 'Not running: start it with start_rumooz.bat' : 'Open'}</span>
          </a>
          <a className="module butter" href="/learn">
            <span className="module-n">3</span>
            <b>Learn to sign</b>
            <span>Learn PSL one level at a time, with a teacher and your camera.</span>
            <span className="module-go">Open</span>
          </a>
        </div>
      </section>
    </div>
  )
}
