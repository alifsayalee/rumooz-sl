import { useEffect, useState } from 'react'
import { Band } from './Peep'

const LOCAL = ['localhost', '127.0.0.1'].includes(window.location.hostname)
const LOCAL_T2S = `${window.location.protocol}//${window.location.hostname}:5173/`

/** Rumooz: the three parts of the project in one place. Each card opens one module as it is. */
export function Dashboard() {
  const [avatarUp, setAvatarUp] = useState<boolean | null>(null)
  const [t2s, setT2s] = useState(LOCAL ? LOCAL_T2S : '')
  useEffect(() => {
    // on this computer the avatar page is on port 5173; through a shared link (share_rumooz.bat) it has a link of its own
    const where = LOCAL ? Promise.resolve(LOCAL_T2S)
      : fetch('/api/links').then(r => r.json()).then((d: { text_to_sign?: string }) => d.text_to_sign ?? '').catch(() => '')
    where.then(url => {
      setT2s(url)
      if (!url) { setAvatarUp(false); return }
      fetch(url, { mode: 'no-cors' }).then(() => setAvatarUp(true)).catch(() => setAvatarUp(false))   // is it running?
    })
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
          <a className={`module mint ${avatarUp === false ? 'off' : ''}`} href={t2s || undefined}>
            <span className="module-n">2</span>
            <b>Text to sign</b>
            <span>Type or say a sentence; the avatar signs it in PSL.</span>
            <span className="module-go">{avatarUp === false ? (LOCAL ? 'Not running: start it with start_rumooz.bat' : 'Not shared right now') : 'Open'}</span>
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
