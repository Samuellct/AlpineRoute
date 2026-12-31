// poids du js apres npm run build : ce que charge la premiere page, et chaque fichier
import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'
import { fileURLToPath } from 'node:url'

const DIST = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'dist')
const FIRST_KB = 370      // compresse
const FILE_KB = 500       // brut, hors carte

const html = fs.readFileSync(path.join(DIST, 'index.html'), 'utf8')
const first = [...html.matchAll(/(?:src|href)="\/(assets\/[^"]+\.js)"/g)].map(m => m[1])
const size = f => fs.statSync(path.join(DIST, f)).size / 1000
const gzip = f => zlib.gzipSync(fs.readFileSync(path.join(DIST, f))).length / 1000

const total = first.reduce((s, f) => s + gzip(f), 0)
console.log(`premier chargement : ${total.toFixed(1)} ko gzip (${FIRST_KB} au plus), ${first.map(f => path.basename(f)).join(', ')}`)
const big = fs.readdirSync(path.join(DIST, 'assets')).filter(f => f.endsWith('.js') && !f.startsWith('maplibre') && size(`assets/${f}`) > FILE_KB)
for (const f of big) console.error(`trop gros : ${f} ${size(`assets/${f}`).toFixed(0)} ko (${FILE_KB} au plus)`)
if (total > FIRST_KB) console.error('premier chargement trop lourd')
if (big.length || total > FIRST_KB) process.exit(1)
