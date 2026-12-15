import { useState } from 'react'
import AvatarTest from './pages/AvatarTest'
import LetterPlayer from './pages/LetterPlayer'
import VideoCompare from './pages/VideoCompare'
import DocumentReader from './pages/DocumentReader'
import HfadTrial from './hfad_trial/HfadTrial'   // HFAD-TRIAL
import UserView from './user/UserView'
import { AVATARS, AVATAR_KEYS, AvatarContext, initialAvatar, saveAvatar, type AvatarKey } from './avatars'

const PAGES = {
  letters: 'Sign player', doc: 'Document reader', compare: 'Video vs avatar', test: 'Avatar rig test',
  hfad: 'HFAD trial',   // HFAD-TRIAL
} as const
type PageKey = keyof typeof PAGES

/** "user" = the clean view (default). "testing" = all the tools below, unchanged. ?page=... or ?view=testing opens testing. */
type View = 'user' | 'testing'

function setUrl(view: View, page?: PageKey) {
  const q = new URLSearchParams(location.search)
  q.delete('view'); q.delete('page')
  if (view === 'testing') q.set('page', page ?? 'letters')
  const s = q.toString()
  history.replaceState(null, '', location.pathname + (s ? `?${s}` : ''))
}

export default function App() {
  const params = new URLSearchParams(location.search)
  const initial = (params.get('page') as PageKey) ?? 'letters'
  const [view, setView] = useState<View>(params.has('page') || params.get('view') === 'testing' ? 'testing' : 'user')
  const [page, setPage] = useState<PageKey>(initial in PAGES ? initial : 'letters')
  const [avatar, setAvatar] = useState<AvatarKey>(initialAvatar)
  const [settingsOpen, setSettingsOpen] = useState(false)   // kept here so it stays open when the avatar (and page) re-mounts
  const [docFile, setDocFile] = useState<File | null>(null)  // a document attached in the user view
  const pickAvatar = (k: AvatarKey) => { saveAvatar(k); setAvatar(k) }
  const goPage = (k: PageKey) => { setPage(k); setUrl('testing', k) }
  const goView = (v: View) => { setView(v); setUrl(v, page) }

  if (view === 'user') {
    return (
      <AvatarContext.Provider value={avatar}>
        <UserView key={avatar} onAvatar={pickAvatar} onTesting={() => goView('testing')}
                  settingsOpen={settingsOpen} setSettingsOpen={setSettingsOpen}
                  onDocument={(f) => { setDocFile(f); setView('testing'); setPage('doc'); setUrl('testing', 'doc') }} />
      </AvatarContext.Provider>
    )
  }

  const Page = page === 'letters' ? LetterPlayer : page === 'doc' ? DocumentReader : page === 'compare' ? VideoCompare
    : page === 'hfad' ? HfadTrial   // HFAD-TRIAL
    : AvatarTest
  return (
    <AvatarContext.Provider value={avatar}>
    <div className="app">
      <header>
        <button className="back-user" onClick={() => goView('user')} title="Back to the clean user view">← User view</button>
        <strong>PSL Avatar</strong>
        <nav>
          {(Object.keys(PAGES) as PageKey[]).map((k) => (
            <button key={k} className={k === page ? 'active' : ''} onClick={() => goPage(k)}>{PAGES[k]}</button>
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
      {page === 'doc'
        ? <DocumentReader key={avatar} initialFile={docFile} onInitialFileUsed={() => setDocFile(null)} />
        : <Page key={avatar} />}
    </div>
    </AvatarContext.Provider>
  )
}
