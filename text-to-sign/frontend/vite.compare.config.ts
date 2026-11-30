// EXPERIMENT (v2/v3 compare page): same dev server as vite.config.ts, which now also serves the
// local source videos at /videos/<category>/<video>.mp4. Kept so run-compare.bat keeps working.
//   npx vite --config vite.compare.config.ts      (or run-compare.bat, or just npm run dev)
import base from './vite.config'

export default base
