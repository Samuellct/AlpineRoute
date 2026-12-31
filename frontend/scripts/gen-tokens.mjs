// src/design/tokens.json -> tokens.css pour tailwind, et deux morceaux lus par la carte et les graphiques. Android lira tokens.json
// usage : npm run gen:tokens [-- --check]   (--check : echoue si un fichier genere ne suit plus)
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

// le fond de carte arrive apres le premier affichage : ses couleurs a part. ui ne sert qu'au css
const { ui: _ui, basemap, space: _space, ...lines } = tokens
const json = o => JSON.stringify(o, null, 2) + '\n'
const files = { 'tokens.css': css, 'lines.gen.json': json(lines), 'basemap.gen.json': json(basemap) }

for (const [name, text] of Object.entries(files)) {
  const out = path.join(DIR, name)
  if (!process.argv.includes('--check')) fs.writeFileSync(out, text)
  else if (!fs.existsSync(out) || fs.readFileSync(out, 'utf8').replace(/\r/g, '') !== text) {
    console.error(`src/design/${name} ne suit plus tokens.json : npm run gen:tokens`)
    process.exitCode = 1
  }
}
