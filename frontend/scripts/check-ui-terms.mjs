// controle des termes affiches : les textes vivent dans src/locales/ et chacun a sa ligne dans docs/ui-terms.md
// dans le code, une chaine visible n'est faite que de nombres, d'unites et de noms propres listes dans ce meme fichier
// usage : node scripts/check-ui-terms.mjs [--list]

import fs from 'node:fs'
import path from 'node:path'
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

const here = path.dirname(fileURLToPath(import.meta.url))
const SRC = path.join(here, '..', 'src')
const LOCALES = path.join(SRC, 'locales')
const REGISTRY = path.join(here, '..', '..', 'docs', 'ui-terms.md')

// attributs jsx qui finissent a l'ecran (ou dans un lecteur d'ecran)
const VISIBLE_ATTRS = new Set(['title', 'placeholder', 'aria-label', 'alt', 'label', 'formatter', 'labelFormatter', 'tickFormatter'])
// cles d'objet qui portent un libelle
const LABEL_KEYS = new Set(['label', 'title', 'message', 'text', 'placeholder'])
// tables de libelles en tete de composant
const LABEL_CONST = /(LABELS?|MONTHS|TEXTS?|CREDIT)$/

export function normalize(s) {
  return s.replace(/\s+/g, ' ').trim()
    .replace(/^[\s«"'·:>]+/, '')
    .replace(/[\s»"'·:.…,>]+$/, '')
    .trim()
}

// ---- lecture du registre ----

function readRegistry() {
  const md = fs.readFileSync(REGISTRY, 'utf8')
  const terms = new Set()
  const words = new Set()
  const pending = []
  let section = ''
  for (const line of md.split(/\r?\n/)) {
    const h = line.match(/^##\s+(.*)/)
    if (h) { section = h[1].toLowerCase(); continue }
    if (section.startsWith('noms propres') || section.startsWith('unit')) {
      const m = line.match(/^-\s+`?([^`]+)`?/)
      if (m) words.add(m[1].trim().toLowerCase())
      continue
    }
    if (/^(registre|textes du serveur)/.test(section) && line.startsWith('|')) {
      const cell = line.split('|')[1].trim()
      if (!cell || /^-+$/.test(cell) || cell === 'terme affiché') continue
      if (/à (corriger|revoir)/i.test(line)) pending.push(cell)
      terms.add(normalize(cell.replace(/^`|`$/g, '').replace(/\\\|/g, '|')))
    }
  }
  return { terms, words, pending }
}

// ---- extraction ----

function textParts(node, out) {
  // chaines d'une expression qui peuvent s'afficher (pas les comparaisons ni les cles)
  if (!node) return
  if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) { out.push(node.text); return }
  if (ts.isTemplateExpression(node)) {
    out.push(node.head.text)
    for (const sp of node.templateSpans) { textParts(sp.expression, out); out.push(sp.literal.text) }
    return
  }
  if (ts.isParenthesizedExpression(node)) return textParts(node.expression, out)
  if (ts.isConditionalExpression(node)) { textParts(node.whenTrue, out); textParts(node.whenFalse, out); return }
  if (ts.isBinaryExpression(node)) {
    const k = node.operatorToken.kind
    if (k === ts.SyntaxKind.AmpersandAmpersandToken) return textParts(node.right, out)
    if (k === ts.SyntaxKind.BarBarToken || k === ts.SyntaxKind.QuestionQuestionToken) { textParts(node.left, out); textParts(node.right, out); return }
    if (k === ts.SyntaxKind.PlusToken) { textParts(node.left, out); textParts(node.right, out) }
    return
  }
  if (ts.isArrayLiteralExpression(node)) { node.elements.forEach(e => textParts(e, out)); return }
  // formatters recharts : (v) => `${v} m`
  if (ts.isArrowFunction(node) && !ts.isBlock(node.body)) return textParts(node.body, out)
  // label={{ value: 'km' }} des axes recharts
  if (ts.isObjectLiteralExpression(node)) {
    for (const p of node.properties) {
      if (ts.isPropertyAssignment(p) && p.name.getText() === 'value') textParts(p.initializer, out)
    }
  }
}

function collectFile(file) {
  const code = fs.readFileSync(file, 'utf8')
  const sf = ts.createSourceFile(file, code, ts.ScriptTarget.Latest, true, file.endsWith('x') ? ts.ScriptKind.TSX : ts.ScriptKind.TS)
  const found = []
  const add = (node, strings) => {
    const line = sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1
    for (const s of strings) {
      const n = normalize(s)
      if (/\p{L}/u.test(n)) found.push({ text: n, where: `${path.relative(SRC, file)}:${line}` })
    }
  }

  const visit = node => {
    if (ts.isJsxText(node)) add(node, [node.text])

    else if (ts.isJsxAttribute(node) && VISIBLE_ATTRS.has(node.name.getText(sf))) {
      const init = node.initializer
      const out = []
      if (init && ts.isStringLiteral(init)) out.push(init.text)
      else if (init && ts.isJsxExpression(init)) textParts(init.expression, out)
      add(node, out)
    }

    // {expr} entre balises (pas les attributs)
    else if (ts.isJsxExpression(node) && node.parent && !ts.isJsxAttribute(node.parent)) {
      const out = []
      textParts(node.expression, out)
      add(node, out)
    }

    else if (ts.isPropertyAssignment(node) && LABEL_KEYS.has(node.name.getText(sf).replace(/['"]/g, ''))) {
      const out = []
      textParts(node.initializer, out)
      add(node, out)
    }

    else if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && LABEL_CONST.test(node.name.text) && node.initializer) {
      const out = []
      const init = node.initializer
      if (ts.isArrayLiteralExpression(init) || ts.isStringLiteral(init)) textParts(init, out)
      else if (ts.isObjectLiteralExpression(init)) {
        for (const p of init.properties) if (ts.isPropertyAssignment(p)) textParts(p.initializer, out)
      }
      add(node, out)
    }

    // popups construits a la main, messages d'erreur remontes a l'ecran
    else if (ts.isCallExpression(node) && node.expression.getText(sf) === 'popupContent') {
      const out = []
      node.arguments.forEach(a => textParts(a, out))
      add(node, out)
    }
    else if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.EqualsToken
      && /\.textContent$/.test(node.left.getText(sf))) {
      const out = []
      textParts(node.right, out)
      add(node, out)
    }

    ts.forEachChild(node, visit)
  }
  visit(sf)
  return found
}

function walk(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap(e => {
    const p = path.join(dir, e.name)
    if (e.isDirectory()) return walk(p)
    return /\.(ts|tsx)$/.test(e.name) && !/\.(d|test)\.ts$/.test(e.name) ? [p] : []
  })
}

// textes de locales/ ; {nom} est rendu par {} comme ceux du serveur
const readLocale = f => JSON.parse(fs.readFileSync(path.join(LOCALES, f), 'utf8'))
const later = readLocale('fr.more.json')
const locale = { ...readLocale('fr.json'), ...later }
const collectLocale = () => Object.entries(locale)
  .map(([key, text]) => ({ text: normalize(text.replace(/\{\w+\}/g, '{}')), where: `locales/${key in later ? 'fr.more' : 'fr'}.json ${key}` }))


// releve du code python, sans l'executer : textes ({} = valeur calculee) ou codes
function readServer(...args) {
  const script = path.join(here, '..', '..', 'backend', 'scripts', 'list_server_texts.py')
  for (const py of ['python3', 'python']) {
    const r = spawnSync(py, [script, ...args], { encoding: 'utf8' })
    if (r.status === 0) return JSON.parse(r.stdout)
  }
  console.error('textes du serveur illisibles : python introuvable ou list_server_texts.py en echec')
  process.exit(1)
}
const collectServer = () => readServer().map(t => ({ ...t, text: normalize(t.text) }))

// aucune promesse sur un terrain ou un itineraire ; "non vérifié" reste permis
const FORBIDDEN = /(?<![\p{L}])(sûre?s?|optima(?:le?s?|ux)|(?<!non |pas )vérifiée?s?)(?![\p{L}])/iu

// nombre, unite ou nom propre seulement
function onlyAllowedWords(text, words) {
  const tokens = text.toLowerCase().split(/[\s/,:;()+=<>?!·]+/).filter(Boolean)
  return tokens.every(t => /^[\d.,%°+-]+$/.test(t) || words.has(t))
}

// ---- main ----

const list = process.argv.includes('--list')
const inCode = walk(SRC).flatMap(collectFile)
const found = [...collectLocale(), ...collectServer()]

if (list) {
  const seen = new Map()
  for (const f of found) if (!seen.has(f.text)) seen.set(f.text, f.where)
  for (const [t, w] of [...seen].sort((a, b) => a[0].localeCompare(b[0], 'fr'))) console.log(`${t}\t${w}`)
  console.log(`\n${seen.size} chaines distinctes`)
  process.exit(0)
}

const { terms, words, pending } = readRegistry()
const promises = found.filter(f => FORBIDDEN.test(f.text))
for (const f of promises) console.error(`mot interdit : ${f.where}  "${f.text}"`)
for (const p of pending) console.error(`entree a regler dans docs/ui-terms.md : "${p}"`)
const missing = found.filter(f => !terms.has(f.text) && !onlyAllowedWords(f.text, words))
if (missing.length) {
  console.error('termes hors registre (docs/ui-terms.md) :')
  for (const m of missing) console.error(`  ${m.where}  "${m.text}"`)
}
const hard = inCode.filter(f => !onlyAllowedWords(f.text, words))
for (const h of hard) console.error(`texte en dur, a mettre dans locales/fr.json : ${h.where}  "${h.text}"`)
// cles que plus rien n'affiche : `famille.${...}` compte pour toute la famille
const code = walk(SRC).map(f => fs.readFileSync(f, 'utf8')).join('\n')
const idle = Object.keys(locale).filter(k => !code.includes(`'${k}'`) && !code.includes(`\`${k.split('.')[0]}.`) && !['errors', 'reasons', 'steps'].includes(k.split('.')[0]))
for (const k of idle) console.error(`cle inutilisee dans locales/fr.json : ${k}`)
// un texte charge a la demande se demande : sans l'import, l'ecran plante
const LATER = new RegExp(`['\`](${[...new Set(Object.keys(later).map(k => k.split('.')[0]))].join('|')})\\.[\\w$]`)
const unloaded = walk(SRC).filter(f => !/i18n|schema/.test(f) && LATER.test(fs.readFileSync(f, 'utf8')) && !/i18nMore'/.test(fs.readFileSync(f, 'utf8')))
for (const f of unloaded) console.error(`import de i18nMore manquant : ${path.relative(SRC, f)}`)
// chaque code que le serveur envoie seul doit se dire en francais
// les couches du calcul (layers) ne s'affichent plus
const mute = Object.entries(readServer('--codes')).filter(([family]) => family !== 'layers')
  .flatMap(([family, codes]) => Object.entries(codes).filter(([c]) => !locale[`${family}.${c}`]).map(([c, where]) => `${family}.${c} (${where})`))
for (const m of mute) console.error(`code sans libelle dans locales/fr.json : ${m}`)
if (missing.length || promises.length || pending.length || mute.length || hard.length || idle.length || unloaded.length) process.exit(1)
console.log(`ui-terms ok : ${found.length} chaines, ${terms.size} termes au registre`)
