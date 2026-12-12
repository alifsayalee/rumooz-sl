// Lets Node run the app's TypeScript sources directly in tests:
// imports written without an extension ('./player', '../signSources') resolve to .ts / index.ts,
// as Vite does. Used by:  node --import ./tests/register.mjs --test ...  (npm test)
import { register } from 'node:module'
register('./resolve-ts.mjs', import.meta.url)
