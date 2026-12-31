// src/design/tokens.json -> tokens.css pour tailwind. Le meme json sert a la carte, aux graphiques, et plus tard a android
// usage : npm run gen:tokens [-- --check]   (--check : echoue si le css ne suit plus le json)
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'src', 'design')
const tokens = JSON.parse(fs.readFileSync(path.join(DIR, 'tokens.json'), 'utf8'))

// --color-* remis a zero : bg-gray-700 et consorts n'existent plus
const css = [
  '/* fichier genere par scripts/gen-tokens.mjs, ne pas modifier */',
  '@theme {',
  '  --color-*: initial;',
  ...Object.entries(tokens.ui).map(([k, v]) => `  --color-${k}: ${v};`),
  '}', '',
].join('\n')

const out = path.join(DIR, 'tokens.css')
if (process.argv.includes('--check')) {
  if (fs.readFileSync(out, 'utf8').replace(/\r/g, '') !== css) {
    console.error('src/design/tokens.css ne suit plus tokens.json : npm run gen:tokens')
    process.exit(1)
  }
} else fs.writeFileSync(out, css)
