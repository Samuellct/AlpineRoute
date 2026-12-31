// types et formes du client, tires de docs/openapi.json
// usage : npm run gen:api [-- --check]   (--check : echoue si les fichiers ne sont plus ceux du contrat)

import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import openapiTS, { astToString } from 'openapi-typescript'

const here = path.dirname(fileURLToPath(import.meta.url))
const CONTRACT = path.join(here, '..', '..', 'docs', 'openapi.json')
const OUT = path.join(here, '..', 'src', 'api')
const HEADER = '// fichier genere par scripts/gen-api.mjs, ne pas modifier\n'

// reponses lues par l'app
const CHECKED = ['JobCreated', 'JobState', 'RouteList', 'RouteDetail', 'ZoneList', 'Done', 'PlaceList', 'FeatureCollection', 'MapFiles']

const doc = JSON.parse(fs.readFileSync(CONTRACT, 'utf8'))

async function types() {
  // un champ avec une valeur par defaut peut manquer dans une reponse (exclude_unset cote serveur)
  const closed = structuredClone(doc)
  // un champ en plus est admis a la lecture, mais le code ne lit que les champs decrits
  for (const s of Object.values(closed.components.schemas)) if (s.properties) delete s.additionalProperties
  const ast = await openapiTS(closed, { defaultNonNullable: false })
  return HEADER + astToString(ast)
}

// titres, descriptions et valeurs par defaut ne servent pas a verifier
function slim(node) {
  if (Array.isArray(node)) return node.map(slim)
  if (!node || typeof node !== 'object') return node
  const out = {}
  for (const [k, v] of Object.entries(node)) {
    if (k === 'properties') out[k] = Object.fromEntries(Object.entries(v).map(([n, p]) => [n, slim(p)]))
    else if (!['title', 'description', 'default'].includes(k)) {
      out[k] = k === '$ref' ? v.replace('#/components/schemas/', '#/$defs/') : slim(v)
    }
  }
  return out
}

// les schemas atteints depuis CHECKED, lus par src/api/check.ts (un validateur compile pesait 12 ko compresses)
function shapes() {
  const all = slim(doc.components.schemas)
  const kept = {}
  const keep = name => {
    if (kept[name]) return
    kept[name] = all[name]
    for (const [, ref] of JSON.stringify(all[name]).matchAll(/"#\/\$defs\/(\w+)"/g)) keep(ref)
  }
  CHECKED.forEach(keep)
  const known = new Set(['type', 'properties', 'required', 'additionalProperties', 'items', '$ref', 'anyOf', 'enum', 'const', 'minimum', 'maximum', 'minItems', 'maxItems'])
  const walk = node => {
    if (Array.isArray(node)) return node.forEach(walk)
    if (!node || typeof node !== 'object') return
    for (const [k, v] of Object.entries(node)) {
      if (!known.has(k)) throw new Error(`mot de schema inconnu de check.ts : ${k}`)
      if (k === 'properties') Object.values(v).forEach(walk)
      else if (['items', 'anyOf'].includes(k)) walk(v)
    }
  }
  Object.values(kept).forEach(walk)
  return JSON.stringify(Object.fromEntries(Object.entries(kept).sort()), (k, v) => (k === 'additionalProperties' ? undefined : v)) + '\n'
}

const files = { 'schema.d.ts': await types(), 'shapes.json': shapes() }
const check = process.argv.includes('--check')
const read = f => (fs.existsSync(f) ? fs.readFileSync(f, 'utf8').replace(/\r\n/g, '\n') : '')
for (const [name, text] of Object.entries(files)) {
  const file = path.join(OUT, name)
  if (check && read(file) !== text) {
    console.error(`src/api/${name} ne correspond plus au contrat : relancer npm run gen:api`)
    process.exitCode = 1
  }
  if (!check) fs.writeFileSync(file, text)
}
