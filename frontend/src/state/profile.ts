// profil du marcheur, garde dans ce navigateur seulement
import { DEFAULT_HIKING, type Activity, type HikerProfile, type LooseProfile, type ProfileDraft } from '../types'

const KEY = 'alpineroute.hikerProfile'
// avant la version 2, un clic sur Alpinisme enregistrait T6, glacier et escalade sans rien demander
const VERSION = 2

// pentes proposees hors sentier, bornes du serveur aux deux bouts
export const SLOPES: Record<Activity, number[]> = { hiking: [20, 25, 30, 35, 40, 45], alpinism: [30, 35, 40, 45, 50, 55, 60] }
// alpinisme : prudent d'office, demande avec le niveau
const CAREFUL = { max_slope_deg: 45, max_step_m: 30 }

// forme propre : rien hors bornes, rien d'inutile
export function parseProfile(p: LooseProfile | null | undefined): HikerProfile | null {
  if (!p || typeof p.max_grade !== 'number' || p.max_grade < 1 || p.max_grade > 6) return null
  const activity = p.activity === 'alpinism' ? 'alpinism' : 'hiking'
  const number = (v: unknown, min: number, max: number) => typeof v === 'number' && v >= min && v <= max ? v : undefined
  const slope = number(p.max_slope_deg, SLOPES[activity][0], SLOPES[activity].at(-1)!), step = number(p.max_step_m, 0, 60), pace = number(p.pace, 0.7, 1.5)
  return {
    activity, max_grade: p.max_grade, glacier: !!p.glacier, climbing: !!p.climbing,
    ...slope !== undefined && { max_slope_deg: slope },
    ...step !== undefined && { max_step_m: step },
    ...pace !== undefined && pace !== 1 && { pace },
    ...p.stay_on_trails && { stay_on_trails: true },
    // neutre en alpinisme seulement, glacier accepte : le serveur refuse le reste
    ...p.avoid_glacier === false && activity === 'alpinism' && p.glacier && { avoid_glacier: false },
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
  const p = stored(activity)
  // alpinisme choisi avant que pente et hauteur soient demandees : a revoir une fois
  return activity === 'alpinism' && (p?.max_slope_deg === undefined || p.max_step_m === undefined) ? null : p
}

// ce que la fenetre du niveau montre en s'ouvrant
export function draftFor(activity: Activity): ProfileDraft {
  const p = stored(activity)
  if (activity === 'hiking') return p ?? DEFAULT_HIKING
  return { ...CAREFUL, ...(p ?? { activity, max_grade: null, glacier: null, climbing: null }) }
}

function stored(activity: Activity): HikerProfile | null {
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
