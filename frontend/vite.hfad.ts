// HFAD-TRIAL: serves the separate HFAD data for the "HFAD trial" page. Nothing else uses it.
//   /hfad_clips/...   -> ../data/hfad/clips   (backend/hfad/build_clips_hfad.py)
//   /hfad_videos/...  -> ../data/hfad/raw/videos (HFAD source .mp4)
// To remove the trial: see src/hfad_trial/README.md
import type { Plugin } from 'vite'
import fs from 'node:fs'
import path from 'node:path'

const HFAD_DIR = path.resolve(import.meta.dirname, process.env.HFAD_DATA_DIR ?? '../data/hfad')

function serve(route: string, dir: string, type: string): Plugin {
  return {
    name: `hfad-trial${route.replace('/', '-')}`,
    configureServer(server) {
      server.middlewares.use(route, (req, res, next) => {
        const file = path.join(dir, decodeURIComponent((req.url ?? '/').split('?')[0]))
        if (!file.startsWith(dir) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) return next()
        const size = fs.statSync(file).size
        res.setHeader('Content-Type', type)
        res.setHeader('Cache-Control', 'no-cache')
        res.setHeader('Accept-Ranges', 'bytes')
        const m = req.headers.range && /bytes=(\d*)-(\d*)/.exec(req.headers.range)
        if (m) {   // byte ranges so the browser can seek in the videos
          const start = m[1] ? Number(m[1]) : Math.max(0, size - Number(m[2]))
          const end = m[1] && m[2] ? Math.min(Number(m[2]), size - 1) : size - 1
          if (start >= size || start > end) { res.statusCode = 416; res.setHeader('Content-Range', `bytes */${size}`); res.end(); return }
          res.statusCode = 206
          res.setHeader('Content-Range', `bytes ${start}-${end}/${size}`)
          res.setHeader('Content-Length', String(end - start + 1))
          fs.createReadStream(file, { start, end }).pipe(res)
        } else {
          res.setHeader('Content-Length', String(size))
          fs.createReadStream(file).pipe(res)
        }
      })
    },
  }
}

export function hfadTrial(): Plugin[] {
  return [
    serve('/hfad_clips', path.join(HFAD_DIR, 'clips'), 'application/json; charset=utf-8'),
    serve('/hfad_videos', path.join(HFAD_DIR, 'raw', 'videos'), 'video/mp4'),
  ]
}
