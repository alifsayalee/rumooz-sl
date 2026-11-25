import { useState } from 'react'
import AvatarTest from './pages/AvatarTest'
import LetterPlayer from './pages/LetterPlayer'
import VideoCompare from './pages/VideoCompare'

const PAGES = { letters: 'Sign player', compare: 'Video vs avatar', test: 'Avatar rig test' } as const
type PageKey = keyof typeof PAGES

export default function App() {
  const initial = (new URLSearchParams(location.search).get('page') as PageKey) ?? 'letters'
  const [page, setPage] = useState<PageKey>(initial in PAGES ? initial : 'letters')
  return (
    <div className="app">
      <header>
        <strong>PSL Avatar</strong>
        <nav>
          {(Object.keys(PAGES) as PageKey[]).map((k) => (
            <button key={k} className={k === page ? 'active' : ''} onClick={() => setPage(k)}>{PAGES[k]}</button>
          ))}
        </nav>
      </header>
      {page === 'letters' ? <LetterPlayer /> : page === 'compare' ? <VideoCompare /> : <AvatarTest />}
    </div>
  )
}
