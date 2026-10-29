import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'node:fs'
import path from 'node:path'

// Clips are produced by the backend pipeline in ../data/clips.
// Until the FastAPI backend exists, the dev server serves that folder at /clips/.
const CLIPS_DIR = path.resolve(import.meta.dirname, process.env.PSL_CLIPS_DIR ?? '../data/clips')

function serveClips(): Plugin {
  return {
    name: 'serve-clips',
    configureServer(server) {
      server.middlewares.use('/clips', (req, res, next) => {
        const rel = decodeURIComponent((req.url ?? '/').split('?')[0])
        const file = path.join(CLIPS_DIR, rel)
        if (!file.startsWith(CLIPS_DIR) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) return next()
        res.setHeader('Content-Type', 'application/json; charset=utf-8')
        res.setHeader('Cache-Control', 'no-cache')
        fs.createReadStream(file).pipe(res)
      })
    },
  }
}

export default defineConfig({
  plugins: [react(), serveClips()],
  server: { host: true, port: 5173 },   // host: true -> open from your phone on the same Wi-Fi
})
