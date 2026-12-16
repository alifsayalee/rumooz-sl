import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { Root } from './Root'
import '@fontsource-variable/inter'
import '@fontsource/noto-nastaliq-urdu/400.css'
import './styles.css'

createRoot(document.getElementById('root')!).render(<StrictMode><Root /></StrictMode>)
