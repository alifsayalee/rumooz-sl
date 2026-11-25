import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'node:fs'
import path from 'node:path'

// Clips are produced by the backend pipeline in ../data/clips.
// Until the FastAPI backend exists, the dev server serves that folder at /clips/.
const CLIPS_DIR = path.resolve(import.meta.dirname, process.env.PSL_CLIPS_DIR ?? '../data/clips')
// clips built by the newer pipeline (backend/pipeline/build_clips_v3.py), served at /clips_v3/
const CLIPS_V3_DIR = path.resolve(import.meta.dirname, process.env.PSL_CLIPS_V3_DIR ?? '../data/clips_v3')
// clips with complete signs (backend/pipeline/build_clips_v4.py), served at /clips_v4/
const CLIPS_V4_DIR = path.resolve(import.meta.dirname, process.env.PSL_CLIPS_V4_DIR ?? '../data/clips_v4')

function serveClips(route = '/clips', dir = CLIPS_DIR): Plugin {
  return {
    name: `serve-clips${route === '/clips' ? '' : route.replace('/', '-')}`,
    configureServer(server) {
      server.middlewares.use(route, (req, res, next) => {
        const rel = decodeURIComponent((req.url ?? '/').split('?')[0])
        const file = path.join(dir, rel)
        if (!file.startsWith(dir) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) return next()
        res.setHeader('Content-Type', 'application/json; charset=utf-8')
        res.setHeader('Cache-Control', 'no-cache')
        fs.createReadStream(file).pipe(res)
      })
    },
  }
}

export default defineConfig({
  plugins: [react(), serveClips(), serveClips('/clips_v3', CLIPS_V3_DIR), serveClips('/clips_v4', CLIPS_V4_DIR)],
  server: { host: true, port: 5173 },   // host: true -> open from your phone on the same Wi-Fi
})
