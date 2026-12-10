import { useState } from 'react'
import AvatarTest from './pages/AvatarTest'
import LetterPlayer from './pages/LetterPlayer'
import VideoCompare from './pages/VideoCompare'
import DocumentReader from './pages/DocumentReader'
import HfadTrial from './hfad_trial/HfadTrial'   // HFAD-TRIAL
import { AVATARS, AVATAR_KEYS, AvatarContext, initialAvatar, saveAvatar, type AvatarKey } from './avatars'

const PAGES = {
  letters: 'Sign player', doc: 'Document reader', compare: 'Video vs avatar', test: 'Avatar rig test',
  hfad: 'HFAD trial',   // HFAD-TRIAL
} as const
type PageKey = keyof typeof PAGES

export default function App() {
  const initial = (new URLSearchParams(location.search).get('page') as PageKey) ?? 'letters'
  const [page, setPage] = useState<PageKey>(initial in PAGES ? initial : 'letters')
  const [avatar, setAvatar] = useState<AvatarKey>(initialAvatar)
  const pickAvatar = (k: AvatarKey) => { saveAvatar(k); setAvatar(k) }
  const Page = page === 'letters' ? LetterPlayer : page === 'doc' ? DocumentReader : page === 'compare' ? VideoCompare
    : page === 'hfad' ? HfadTrial   // HFAD-TRIAL
    : AvatarTest
  return (
    <AvatarContext.Provider value={avatar}>
    <div className="app">
      <header>
        <strong>PSL Avatar</strong>
        <nav>
          {(Object.keys(PAGES) as PageKey[]).map((k) => (
            <button key={k} className={k === page ? 'active' : ''} onClick={() => setPage(k)}>{PAGES[k]}</button>
          ))}
        </nav>
        <label className="avatar-pick" title="Which avatar signs (remembered; or add ?avatar=miko to the URL)">
          Avatar{' '}
          <select value={avatar} onChange={(e) => pickAvatar(e.target.value as AvatarKey)}>
            {AVATAR_KEYS.map((k) => <option key={k} value={k}>{AVATARS[k].label}</option>)}
          </select>
          {AVATARS[avatar].credit && <span className="muted"> {AVATARS[avatar].credit}</span>}
        </label>
      </header>
      {/* key: switching avatar re-mounts the page, which loads the new avatar and its clips */}
      <Page key={avatar} />
    </div>
    </AvatarContext.Provider>
  )
}
