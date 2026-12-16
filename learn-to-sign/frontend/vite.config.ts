import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'node:fs'
import path from 'node:path'

// MediaPipe's browser files (for the live framing coach) are served from node_modules in development
// and copied into dist/mediapipe-wasm by the build, so nothing is fetched from the internet.
const WASM = path.resolve(import.meta.dirname, 'node_modules/@mediapipe/tasks-vision/wasm')
function mediapipeWasm(): Plugin {
  return {
    name: 'mediapipe-wasm',
    configureServer(server) {
      server.middlewares.use('/mediapipe-wasm', (req, res, next) => {
        const file = path.join(WASM, path.basename(decodeURIComponent((req.url ?? '').split('?')[0])))
        if (!fs.existsSync(file)) return next()
        res.setHeader('Content-Type', file.endsWith('.wasm') ? 'application/wasm' : 'text/javascript')
        fs.createReadStream(file).pipe(res)
      })
    },
    writeBundle(options) {
      const out = path.join(options.dir ?? 'dist', 'mediapipe-wasm')
      fs.mkdirSync(out, { recursive: true })
      for (const f of fs.readdirSync(WASM)) fs.copyFileSync(path.join(WASM, f), path.join(out, f))
    },
  }
}

// The page talks to the local Python server (learn-to-sign/backend/server/app.py) on port 8765.
// In development Vite forwards /api there; after `npm run build` the Python server serves the page itself.
// @t2s = Waleed's text-to-sign frontend (avatar player), imported as it is, so his changes arrive with git pull.
// react and three are taken from this folder only, so the page never loads two copies of them.
const T2S = path.resolve(import.meta.dirname, '../../text-to-sign/frontend/src')
const avatarRoutes = ['/avatar', '/clips_v4', '/clips_v4_miko', '/clips_hfad']
export default defineConfig({
  plugins: [react(), mediapipeWasm()],
  resolve: { alias: { '@t2s': T2S }, dedupe: ['react', 'react-dom', 'three', '@pixiv/three-vrm'] },
  server: {
    port: 5174,
    fs: { allow: [path.resolve(import.meta.dirname, '../..')] },
    proxy: Object.fromEntries(['/api', ...avatarRoutes].map(r => [r, 'http://127.0.0.1:8765'])),
  },
})
