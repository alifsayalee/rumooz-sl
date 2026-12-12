import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'node:fs'
import path from 'node:path'
import { hfadTrial } from './vite.hfad'   // HFAD-TRIAL
import { speechApi } from './vite.speech'   // SPEECH: /api/speech -> Groq Whisper (audio -> English)

// Clips are produced by the backend pipeline in ../data/clips.
// Until the FastAPI backend exists, the dev server serves that folder at /clips/.
const CLIPS_DIR = path.resolve(import.meta.dirname, process.env.PSL_CLIPS_DIR ?? '../data/clips')
// clips built by the newer pipeline (backend/pipeline/build_clips_v3.py), served at /clips_v3/
const CLIPS_V3_DIR = path.resolve(import.meta.dirname, process.env.PSL_CLIPS_V3_DIR ?? '../data/clips_v3')
// clips with complete signs (backend/pipeline/build_clips_v4.py), served at /clips_v4/
const CLIPS_V4_DIR = path.resolve(import.meta.dirname, process.env.PSL_CLIPS_V4_DIR ?? '../data/clips_v4')
// v4 clips built for the Miko avatar's bigger hands (backend/pipeline/build_clips_v4_miko.py), served at /clips_v4_miko/
const CLIPS_V4_MIKO_DIR = path.resolve(import.meta.dirname, process.env.PSL_CLIPS_V4_MIKO_DIR ?? '../data/clips_v4_miko')
// HFAD signs (backend/hfad/build_clips_hfad.py), served at /clips_hfad/: the Sign player and Document reader use them
// for words psl.org.pk has no sign for (src/signSources.ts). The HFAD trial page has its own route (vite.hfad.ts).
const HFAD_CLIPS_DIR = path.resolve(import.meta.dirname, process.env.PSL_HFAD_CLIPS_DIR ?? '../data/hfad/clips')
// source videos (for the "Video vs avatar" page), served at /videos/<category>/<video>.mp4
const VIDEOS_DIR = path.resolve(import.meta.dirname, process.env.PSL_VIDEOS_DIR ?? '../data/raw/psl_dictionary/videos')

/** true if file is inside dir. A plain startsWith(dir) also let '/clips/../clips_v3/...' through to sibling
 *  folders whose names start the same (defect D-11, Dec 2026). */
export function inside(dir: string, file: string) {
  const rel = path.relative(dir, file)
  return !!rel && !rel.startsWith('..') && !path.isAbsolute(rel)
}

function serveClips(route = '/clips', dir = CLIPS_DIR): Plugin {
  return {
    name: `serve-clips${route === '/clips' ? '' : route.replace('/', '-')}`,
    configureServer(server) {
      server.middlewares.use(route, (req, res, next) => {
        const rel = decodeURIComponent((req.url ?? '/').split('?')[0])
        const file = path.join(dir, rel)
        if (!inside(dir, file) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) return next()
        res.setHeader('Content-Type', 'application/json; charset=utf-8')
        res.setHeader('Cache-Control', 'no-cache')
        fs.createReadStream(file).pipe(res)
      })
    },
  }
}

/** Serves the local .mp4 files, with byte-range support so the browser can seek. */
function serveVideos(): Plugin {
  return {
    name: 'serve-source-videos',
    configureServer(server) {
      server.middlewares.use('/videos', (req, res, next) => {
        const rel = decodeURIComponent((req.url ?? '/').split('?')[0])
        const file = path.join(VIDEOS_DIR, rel)
        if (!inside(VIDEOS_DIR, file) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
          res.statusCode = 404
          res.end('video not found')
          return
        }
        const size = fs.statSync(file).size
        res.setHeader('Content-Type', 'video/mp4')
        res.setHeader('Accept-Ranges', 'bytes')
        const m = req.headers.range && /bytes=(\d*)-(\d*)/.exec(req.headers.range)
        if (m) {
          const start = m[1] ? Number(m[1]) : Math.max(0, size - Number(m[2]))
          const end = m[1] && m[2] ? Math.min(Number(m[2]), size - 1) : size - 1
          if (start >= size || start > end) {
            res.statusCode = 416
            res.setHeader('Content-Range', `bytes */${size}`)
            res.end()
            return
          }
          res.statusCode = 206
          res.setHeader('Content-Range', `bytes ${start}-${end}/${size}`)
          res.setHeader('Content-Length', String(end - start + 1))
          fs.createReadStream(file, { start, end }).pipe(res)
        } else {
          res.setHeader('Content-Length', String(size))
          fs.createReadStream(file).pipe(res)
        }
        void next
      })
    },
  }
}

export default defineConfig({
  plugins: [react(), serveClips(), serveClips('/clips_v3', CLIPS_V3_DIR), serveClips('/clips_v4', CLIPS_V4_DIR), serveClips('/clips_v4_miko', CLIPS_V4_MIKO_DIR), serveClips('/clips_hfad', HFAD_CLIPS_DIR), serveVideos(),
    ...hfadTrial(),   // HFAD-TRIAL
    speechApi(),   // SPEECH
  ],
  server: { host: true, port: 5173 },   // host: true -> open from your phone on the same Wi-Fi
})
