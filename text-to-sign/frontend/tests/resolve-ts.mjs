// Node loader hooks for the tests: run the app's TypeScript sources without a build step or Node flags.
//  - resolve: imports without an extension ('./player', '../signSources') find .ts / index.ts, as in Vite
//  - load:    .ts files are turned into JavaScript with Vite's own TypeScript transform (oxc), so this
//             works on any Node 22+ (no --experimental-transform-types, which some Node versions reject)
import { readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'

export async function resolve(specifier, context, next) {
  try {
    return await next(specifier, context)
  } catch (err) {
    if (specifier.startsWith('.') && !/\.[cm]?[jt]sx?$/.test(specifier)) {
      for (const ext of ['.ts', '.tsx', '/index.ts']) {
        try { return await next(specifier + ext, context) } catch { /* try next */ }
      }
    }
    throw err
  }
}

let transform
export async function load(url, context, next) {
  if (url.startsWith('file:') && /\.tsx?$/.test(url) && !url.includes('/node_modules/')) {
    transform ??= (await import('vite')).transformWithOxc
    const file = fileURLToPath(url)
    const { code } = await transform(await readFile(file, 'utf8'), file)
    return { format: 'module', source: code, shortCircuit: true }
  }
  return next(url, context)
}
