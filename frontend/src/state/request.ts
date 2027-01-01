// l'itineraire demande : points, reglages, profil. Se lit et s'ecrit dans le fragment de l'adresse
import { DEFAULT_DEPARTURE_H, fromTimeInput, isNear, toTimeInput } from '../time'
import type { Activity, CalcInput, HikerProfile, MarkerPoint, RouteParams, UserZone } from '../types'
import { profileFor } from './profile'

export interface RouteRequest {
  start: MarkerPoint | null
  end: MarkerPoint | null
  params: RouteParams
  departureHour: number | null   // null = heure par defaut de l'activite
  activity: Activity
  profile: HikerProfile | null   // null = a demander avant de calculer
}

const PARAMS: RouteParams = { month: 7, acclimatized: true, n_alternatives: 2 }

// acclimatation et nombre d'itineraires : gardes dans ce navigateur, une adresse partagee passe devant
const KEPT = 'alpineroute.params'
export const saveParams = ({ acclimatized, n_alternatives }: RouteParams) => localStorage.setItem(KEPT, JSON.stringify({ acclimatized, n_alternatives }))
export const forgetParams = () => localStorage.removeItem(KEPT)
function keptParams(): RouteParams {
  try {
    const p = JSON.parse(localStorage.getItem(KEPT) ?? '{}')
    return { ...PARAMS, acclimatized: p.acclimatized !== false, n_alternatives: readInt(String(p.n_alternatives), 0, 5, PARAMS.n_alternatives) }
  } catch {
    return PARAMS
  }
}

export const emptyRequest = (profile: HikerProfile | null): RouteRequest => ({
  start: null, end: null, params: keptParams(), departureHour: null, activity: profile?.activity ?? 'hiking', profile,
})

export const departureOf = (r: RouteRequest): number => r.departureHour ?? DEFAULT_DEPARTURE_H[r.activity]

export function calcInput({ start, end, params, profile }: RouteRequest): CalcInput | null {
  return start && end && profile ? { start, end, params, profile } : null
}

// ce dont depend un resultat ; l'heure de depart n'en est pas
export interface Settings { request: string; zones: string | null }

export function settingsOf(r: RouteRequest, zones: UserZone[] | undefined): Settings {
  const at = (p: MarkerPoint | null) => p && [p.lng, p.lat]     // le nom du lieu ne change pas le calcul
  return {
    request: JSON.stringify([at(r.start), at(r.end), r.params, r.profile]),
    zones: zones ? JSON.stringify(zones.filter(z => z.active).map(z => z.id).sort()) : null,
  }
}

// un reglage a bouge depuis le resultat affiche. Zones pas encore lues : on ne sait pas, on ne dit rien
export function isStale(then: Settings | null, now: Settings): boolean {
  if (!then) return false
  return then.request !== now.request || (then.zones !== null && now.zones !== null && then.zones !== now.zones)
}

// ---- adresse ----
// apres le # : n'atteint jamais le journal du serveur. Le profil n'y est pas, chacun garde le sien

const point = (p: MarkerPoint) => `${p.lat.toFixed(5)},${p.lng.toFixed(5)}`

export function toHash(r: RouteRequest): string {
  if (!r.start && !r.end && r.departureHour === null && JSON.stringify(r.params) === JSON.stringify(PARAMS)) return ''
  const q: string[] = []
  if (r.start) q.push(`start=${point(r.start)}`)
  if (r.end) q.push(`end=${point(r.end)}`)
  q.push(`activity=${r.activity}`, `month=${r.params.month}`, `time=${toTimeInput(departureOf(r))}`)
  if (r.params.date) q.push(`day=${r.params.date}`)
  if (r.params.conditions) q.push(`snow=${r.params.conditions}`)
  if (!r.params.acclimatized) q.push('acclimatized=no')
  if (r.params.n_alternatives !== PARAMS.n_alternatives) q.push(`alternatives=${r.params.n_alternatives}`)
  return `#${q.join('&')}`
}

function readPoint(text: string | null): MarkerPoint | null {
  const m = text?.match(/^(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)$/)
  if (!m) return null
  const [lat, lng] = [Number(m[1]), Number(m[2])]
  return Math.abs(lat) <= 85 && Math.abs(lng) <= 180 ? { lat, lng } : null
}

function readInt(text: string | null, min: number, max: number, otherwise: number): number {
  return text && /^\d+$/.test(text) && +text >= min && +text <= max ? +text : otherwise
}

// une adresse vient de n'importe qui : ce qui est hors bornes est ignore, et elle n'accorde aucun niveau
export function fromHash(hash: string, base: RouteRequest): RouteRequest {
  const q = new URLSearchParams(hash.replace(/^#/, ''))
  if (!q.size) return base
  const asked = q.get('activity')
  const activity: Activity = asked === 'hiking' || asked === 'alpinism' ? asked : base.activity
  const time = /^([01]\d|2[0-3]):[0-5]\d$/.test(q.get('time') ?? '') ? fromTimeInput(q.get('time')!) : null
  const month = readInt(q.get('month'), 1, 12, PARAMS.month), day = q.get('day') ?? undefined, snow = q.get('snow')
  return {
    start: readPoint(q.get('start')), end: readPoint(q.get('end')), activity,
    params: {
      month, acclimatized: q.get('acclimatized') !== 'no',
      n_alternatives: readInt(q.get('alternatives'), 0, 5, PARAMS.n_alternatives),
      // un jour passe ou trop lointain ne dit plus rien de la neige
      ...isNear(day, month) && { date: day },
      ...(snow === 'dry' || snow === 'snowy') && { conditions: snow },
    },
    departureHour: time === DEFAULT_DEPARTURE_H[activity] ? null : time,
    profile: activity === base.activity ? base.profile : profileFor(activity),
  }
}
