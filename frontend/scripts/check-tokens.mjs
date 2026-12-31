// aucune couleur ecrite hors de src/design/tokens.json, textes lisibles, traits distincts en daltonisme
// usage : npm run check:tokens [-- --list]
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const SRC = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'src')
const tokens = JSON.parse(fs.readFileSync(path.join(SRC, 'design', 'tokens.json'), 'utf8'))
const { ui } = tokens
const errors = []

// ---- couleurs en dur ----
const HARD = /#(?:[0-9a-f]{8}|[0-9a-f]{6}|[0-9a-f]{3,4})\b|\b(?:rgba?|hsla?|oklch)\(/gi
// une classe de couleur qui n'est pas un jeton ne produit aucun css : l'element reste nu, sans erreur
const CLASS = /(?<![\w-])(?:bg|text|border|divide|accent|ring|outline|fill|stroke|from|to|via|placeholder)-([a-z][a-z-]*(?:-\d+)?)(?:\/\d+)?(?![\w[-])/g
const NOT_COLOR = new Set(('xs sm base lg left right center truncate wrap nowrap balance ' +
  't b l r x y box none solid dashed dotted collapse transparent current inherit').split(' '))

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

// ---- contraste des textes, 4,5:1 (wcag 1.4.3) ----
const linear = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255).map(v => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
const luminance = hex => linear(hex).reduce((s, v, i) => s + v * [0.2126, 0.7152, 0.0722][i], 0)
const contrast = (a, b) => { const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05) }
const TEXTS = {
  panel: ['ink', 'ink-soft', 'ink-mute', 'alert-ink', 'accent-ink', 'late'],
  raised: ['ink', 'ink-soft', 'ink-mute', 'ink-off'],
  control: ['ink', 'ink-soft'],
  accent: ['on-accent'], 'accent-strong': ['on-accent'], layer: ['on-accent'], alert: ['on-accent'],
  'accent-tint': ['ink', 'ink-soft'], 'alert-tint': ['alert-ink'],
  note: ['note-ink'], paper: ['paper-ink'],
}
for (const [bg, inks] of Object.entries(TEXTS)) for (const ink of inks) {
  const c = contrast(ui[bg], ui[ink])
  if (c < 4.5) errors.push(`${ink} sur ${bg} : contraste ${c.toFixed(2)}, 4,5 au moins`)
}

// ---- traits confondus : ecart CIE76 en vision normale, protanopie et deuteranopie (Machado 2009) ----
const MIN_GAP = 15
const VISION = [
  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
  [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.01182, 0.04294, 0.968881]],
]
function lab(hex, m) {
  const [r, g, b] = m.map(row => Math.min(1, Math.max(0, row.reduce((s, k, i) => s + k * linear(hex)[i], 0))))
  const f = t => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116
  const x = f((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047), y = f(0.2126 * r + 0.7152 * g + 0.0722 * b), z = f((0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883)
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)]
}
const gap = (a, b) => Math.min(...VISION.map(m => { const q = lab(b, m); return Math.hypot(...lab(a, m).map((v, i) => v - q[i])) }))

const { route, trail, zone, grade, sun, ignSlope } = tokens
const lines = { trace: route.line, raide: route.steep, 'très raide': route.verySteep }
const PAIRS = [
  ['itinéraire', lines, null], ['itinéraire et sentiers', lines, trail], ['itinéraire et pentes IGN', lines, ignSlope],
  ['itinéraire et hors profil', lines, { 'hors profil': route.beyond }],
  ['itinéraire et zones', lines, zone], ['itinéraire et traces alpines', lines, grade],
  ['altitude et passages raides', { bas: route.low, haut: route.high }, { raide: route.steep, 'très raide': route.verySteep }],
  ['sentiers', trail, null], ['zones', zone, null], ['traces alpines', grade, null], ['soleil', sun, null],
]
for (const [name, a, b] of PAIRS) {
  const rows = Object.entries(a).flatMap(([n, x], i) => Object.entries(b ?? a).slice(b ? 0 : i + 1).map(([k, y]) => [gap(x, y), `${n} / ${k}`])).sort((p, q) => p[0] - q[0])
  if (process.argv.includes('--list')) console.log(`${name} : ${rows.slice(0, 3).map(r => `${r[1]} ${r[0].toFixed(1)}`).join(', ')}`)
  for (const [g, n] of rows) if (g < MIN_GAP) errors.push(`${name} : ${n}, écart ${g.toFixed(1)}, ${MIN_GAP} au moins`)
}

for (const e of errors) console.error(e)
console.log(`${files.length} fichiers, ${errors.length} erreur(s)`)
if (errors.length) process.exit(1)
