// profil du marcheur, garde dans ce navigateur seulement
import { DEFAULT_HIKING, type Activity, type HikerProfile } from '../types'

const KEY = 'alpineroute.hikerProfile'
// avant la version 2, un clic sur Alpinisme enregistrait T6, glacier et escalade sans rien demander
const VERSION = 2

export function parseProfile(p: Partial<HikerProfile> | null | undefined): HikerProfile | null {
  if (!p || typeof p.max_grade !== 'number' || p.max_grade < 1 || p.max_grade > 6) return null
  return {
    activity: p.activity === 'alpinism' ? 'alpinism' : 'hiking',
    max_grade: p.max_grade, glacier: !!p.glacier, climbing: !!p.climbing,
  }
}

function readStore() {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? 'null')
  } catch {
    return null
  }
}

function confirmed(activity: Activity): HikerProfile | null {
  const store = readStore()
  if (!store || (activity === 'alpinism' && store.version !== VERSION)) return null
  return parseProfile(store.by_activity?.[activity])
    ?? ((store.activity ?? 'hiking') === activity ? parseProfile(store) : null)
}

// null = jamais choisi, a demander avant le 1er calcul
export function loadProfile(): HikerProfile | null {
  const current = parseProfile(readStore())
  return current && (confirmed(current.activity) ?? confirmed('hiking'))
}

// dernier profil regle pour cette activite ; null = alpinisme jamais regle
export function profileFor(activity: Activity): HikerProfile | null {
  return confirmed(activity) ?? (activity === 'hiking' ? DEFAULT_HIKING : null)
}

// le profil courant a la racine, et un par activite a cote
export function saveProfile(p: HikerProfile) {
  const kept = Object.fromEntries((['hiking', 'alpinism'] as const).map(a => [a, confirmed(a)]).filter(([, v]) => v))
  localStorage.setItem(KEY, JSON.stringify({ ...p, version: VERSION, by_activity: { ...kept, [p.activity]: p } }))
}

// ---- accord : donne en validant la fenetre du niveau, avant le premier calcul ----

// changer le texte (consent.text dans fr.json) = monter ce numero : la fenetre revient une fois
export const CONSENT_VERSION = 1
const CONSENT_KEY = 'alpineroute.consent'

export const hasConsent = (): boolean => localStorage.getItem(CONSENT_KEY) === String(CONSENT_VERSION)
export const giveConsent = () => localStorage.setItem(CONSENT_KEY, String(CONSENT_VERSION))
