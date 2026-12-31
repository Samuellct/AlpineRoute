// la reponse a-t-elle la forme promise par le contrat ? Un champ en plus est admis
// shapes.json ne garde que les mots de schema lus ici, gen-api.mjs refuse les autres
import type { components } from './schema'
import shapes from './shapes.json'

export type Schemas = components['schemas']
export type Checked = Extract<keyof typeof shapes, keyof Schemas>

interface Shape {
  $ref?: string
  type?: string
  properties?: Record<string, Shape>
  required?: string[]
  items?: Shape
  anyOf?: Shape[]
  enum?: unknown[]
  const?: unknown
  minimum?: number
  maximum?: number
  minItems?: number
  maxItems?: number
}

const defs = shapes as unknown as Record<string, Shape>

function typeOf(v: unknown): string {
  if (v === null) return 'null'
  if (Array.isArray(v)) return 'array'
  return typeof v
}

function look(s: Shape, v: unknown, at: string): string | null {
  if (s.$ref) return look(defs[s.$ref.slice('#/$defs/'.length)], v, at)
  if (s.anyOf) return s.anyOf.some(o => look(o, v, at) === null) ? null : at
  if (s.enum && !s.enum.includes(v)) return at
  if (s.const !== undefined && s.const !== v) return at
  if (s.type && (s.type === 'integer' ? !Number.isInteger(v) : typeOf(v) !== s.type)) return at
  if (typeof v === 'number' && (v < (s.minimum ?? -Infinity) || v > (s.maximum ?? Infinity))) return at
  if (Array.isArray(v)) {
    if (v.length < (s.minItems ?? 0) || v.length > (s.maxItems ?? Infinity)) return at
    for (let i = 0; s.items && i < v.length; i++) {
      const bad = look(s.items, v[i], `${at}[${i}]`)
      if (bad) return bad
    }
  } else if (typeOf(v) === 'object') {
    const o = v as Record<string, unknown>
    for (const k of s.required ?? []) if (o[k] === undefined) return `${at}.${k}`
    for (const [k, p] of Object.entries(s.properties ?? {})) {
      const bad = o[k] === undefined ? null : look(p, o[k], `${at}.${k}`)
      if (bad) return bad
    }
  }
  return null
}

// endroit du premier ecart, null si tout va bien
export const problem = (name: Checked, data: unknown): string | null => look(defs[name], data, name)
