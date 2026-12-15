import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The page talks to the local Python server (learn-to-sign/backend/server/app.py) on port 8765.
// In development Vite forwards /api there; after `npm run build` the Python server serves the page itself.
export default defineConfig({
  plugins: [react()],
  server: { port: 5174, proxy: { '/api': 'http://127.0.0.1:8765' } },
})
