// aucune couleur ecrite hors de src/design/tokens.json
// usage : npm run check:tokens
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const SRC = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'src')
const { ui } = JSON.parse(fs.readFileSync(path.join(SRC, 'design', 'tokens.json'), 'utf8'))
const errors = []

// ---- couleurs en dur ----
const HARD = /#(?:[0-9a-f]{8}|[0-9a-f]{6}|[0-9a-f]{3,4})\b|\b(?:rgba?|hsla?|oklch)\(/gi
// une classe de couleur qui n'est pas un jeton ne produit aucun css : l'element reste nu, sans erreur
const CLASS = /(?<![\w-])(?:bg|text|border|divide|accent|ring|outline|fill|stroke|from|to|via|placeholder)-([a-z][a-z-]*(?:-\d+)?)(?:\/\d+)?(?![\w[-])/g
const NOT_COLOR = new Set(('xs sm base lg left right center truncate wrap nowrap balance ' +
  't b l r x y none solid dashed dotted collapse transparent current inherit').split(' '))

const files = fs.readdirSync(SRC, { recursive: true }).map(String)
  .filter(f => /\.(tsx?|css)$/.test(f) && !/^design[\\/]|schema\.d\.ts$|\.test\.ts$/.test(f))
for (const f of files) {
  fs.readFileSync(path.join(SRC, f), 'utf8').split(/\r?\n/).forEach((line, i) => {
    const at = `${f.replaceAll('\\', '/')}:${i + 1}`
    for (const m of line.matchAll(HARD)) errors.push(`${at} couleur en dur ${m[0]}`)
    if (!f.endsWith('.tsx')) return      // les .ts parlent a maplibre (text-size, fill-color...)
    for (const m of line.matchAll(CLASS)) {
      if (m[1] in ui || NOT_COLOR.has(m[1]) || /^\d|^[tblrxy]-\d/.test(m[1])) continue
      errors.push(`${at} ${m[0]} n'est pas un jeton`)
    }
  })
}

for (const e of errors) console.error(e)
console.log(`${files.length} fichiers, ${errors.length} erreur(s)`)
if (errors.length) process.exit(1)
