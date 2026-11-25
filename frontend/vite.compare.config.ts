// EXPERIMENT (v2/v3 compare page): same dev server as vite.config.ts, plus the local source videos
// at /videos/<category>/<video>.mp4 (from ../data/raw/psl_dictionary/videos), so the compare page
// does not depend on the online video links.
//   npx vite --config vite.compare.config.ts      (or run-compare.bat)
// Delete this file and run-compare.bat to remove it; vite.config.ts is not changed.
import { defineConfig, mergeConfig, type Plugin } from 'vite'
import fs from 'node:fs'
import path from 'node:path'
import base from './vite.config'

const VIDEOS_DIR = path.resolve(import.meta.dirname, process.env.PSL_VIDEOS_DIR ?? '../data/raw/psl_dictionary/videos')

function serveVideos(): Plugin {
  return {
    name: 'serve-source-videos',
    configureServer(server) {
      server.middlewares.use('/videos', (req, res, next) => {
        const rel = decodeURIComponent((req.url ?? '/').split('?')[0])
        const file = path.join(VIDEOS_DIR, rel)
        if (!file.startsWith(VIDEOS_DIR) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
          res.statusCode = 404
          res.end('video not found')
          return
        }
        const size = fs.statSync(file).size
        res.setHeader('Content-Type', 'video/mp4')
        res.setHeader('Accept-Ranges', 'bytes')
        const range = req.headers.range && /bytes=(\d*)-(\d*)/.exec(req.headers.range)
        if (range) {                                   // the browser asks for pieces when seeking
          const start = range[1] ? Number(range[1]) : Math.max(0, size - Number(range[2]))
          const end = range[1] && range[2] ? Math.min(Number(range[2]), size - 1) : size - 1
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

export default mergeConfig(base, defineConfig({ plugins: [serveVideos()] }))
