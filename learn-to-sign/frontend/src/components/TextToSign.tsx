import { useEffect, useState } from 'react'

const LOCAL = ['localhost', '127.0.0.1'].includes(window.location.hostname)
const LOCAL_T2S = `${window.location.protocol}//${window.location.hostname}:5173/`

/** Where Waleed's text-to-sign page is: port 5173 on this computer, or its own link when shared (share_rumooz.bat). */
export function textToSignUrl(): Promise<string> {
  if (LOCAL) return Promise.resolve(LOCAL_T2S)
  return fetch('/api/links').then(r => r.json()).then((d: { text_to_sign?: string }) => d.text_to_sign ?? '').catch(() => '')
}
/** Is a page answering at this address? (no-cors: only "did anything answer") */
export const isUp = (url: string) => fetch(url, { mode: 'no-cors' }).then(() => true).catch(() => false)
export const isLocal = LOCAL

/**
 * Text to sign: Waleed's page as it is, filling the window. His page is not changed: a link laid over the
 * "Rumooz" name in its top-left corner goes back to the dashboard.
 */
export function TextToSign() {
  const [url, setUrl] = useState('')
  const [up, setUp] = useState<boolean | null>(null)
  useEffect(() => {
    textToSignUrl().then(u => { setUrl(u); if (u) isUp(u).then(setUp); else setUp(false) })
  }, [])
  return (
    <div className="t2s-page">
      {up && (
        <>
          <iframe className="t2s-frame" src={url} title="Text to sign"
            allow="microphone; camera; clipboard-read; clipboard-write; autoplay; fullscreen" />
          <a className="t2s-home" href="/" aria-label="Rumooz home" title="Rumooz home" />
        </>
      )}
      {up === false && (
        <div className="t2s-off">
          <h2>Text to sign is not running</h2>
          <p className="muted">{LOCAL ? 'Start it with start_rumooz.bat: its window is called "text to sign (5173)".' : 'It is not shared right now.'}</p>
          <a className="pill" href="/">Rumooz home</a>
        </div>
      )}
      {up === null && <div className="t2s-off"><span className="spinner" /></div>}
    </div>
  )
}
