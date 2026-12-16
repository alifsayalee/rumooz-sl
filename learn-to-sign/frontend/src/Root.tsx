import { App } from './App'
import { Dashboard } from './components/Dashboard'
import { SignToText } from './components/SignToText'

/** Which page: the dashboard at /, sign to text, or the learning module (/learn, and every test session). */
export function Root() {
  const path = window.location.pathname
  const q = new URLSearchParams(window.location.search)
  if (path.startsWith('/learn') || q.has('test') || q.has('examiner')) return <App />
  if (path.startsWith('/sign-to-text')) return <SignToText />
  return <Dashboard />
}
