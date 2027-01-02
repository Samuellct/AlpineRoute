// la fiche et la carte : troncons du serveur regroupes en passages, le plus difficile, heures et alertes
import { latestDeparture } from './sun'
import { warningsOf } from './warnings'
import type { RouteFeature, RouteProperties, ShownResult, TrackSegment } from './types'

// road : rue, route ou piste, que le serveur range avec les sentiers
export type PassageKind = 'trail' | 'road' | 'offtrail' | 'gpx' | 'via_ferrata' | 'glacier' | 'steep'

export interface Passage {
  kind: PassageKind
  from: number          // km du serveur
  to: number
  meters: number
  grade: string | null
  deg: number | null    // pente la plus forte connue
  parts: TrackSegment[] // troncons touches : source, dates, relief
  drawn: boolean        // trace dessinee, jamais relevee
  very: number[][]      // dans un passage raide, les morceaux a plus de 55 deg
}

const STEEP_JOIN_KM = 0.15, ICE_JOIN_KM = 0.3, SHORT_M = 30
// un ressaut court ne prend une ligne que s'il est vraiment raide
const STEEP_MIN_M = 15, VERY_STEEP_DEG = 55

const touching = (segments: TrackSegment[], from: number, to: number) => {
  const found = segments.filter(s => s.from_km < to && s.to_km > from)
  return found.length ? found : segments.filter(s => s.from_km <= from && s.to_km >= from).slice(0, 1)
}
const steepest = (parts: TrackSegment[]) => {
  const known = parts.map(s => s.max_slope_deg).filter((d): d is number => d != null)
  return known.length ? Math.round(Math.max(...known)) : null
}

// une rue ou une piste n'a pas besoin de cotation : le serveur ne la compte pas dans les sans cotation
const isRoad = (p: RouteProperties, s: TrackSegment) => s.kind === 'trail' && !s.grade && (p.sac_scale_segments ?? [])
  .some(g => g.sac_scale === 0 && !g.ungraded && Math.min(g.to_km, s.to_km) - Math.max(g.from_km, s.from_km) > (s.to_km - s.from_km) / 2)

// terrain de bout en bout, sans trou ni recouvrement : voisins de meme nature ensemble
export function terrainOf(p: RouteProperties): Passage[] {
  const out: Passage[] = []
  for (const s of p.segments ?? []) {
    const last = out[out.length - 1], kind = isRoad(p, s) ? 'road' : s.kind, drawn = s.trace?.origin === 'drawn'
    if (last && last.kind === kind && last.grade === s.grade && last.drawn === drawn) {
      last.to = s.to_km
      last.meters += s.length_m
      last.parts.push(s)
    } else out.push({ kind, grade: s.grade, from: s.from_km, to: s.to_km, meters: s.length_m, deg: null, parts: [s], drawn, very: [] })
  }
  return mended(out).map(r => ({ ...r, deg: steepest(r.parts) }))
}

// quelques metres d'une autre nature entre deux morceaux pareils (raccord, trou de la couche) : pas une ligne de plus
function mended(list: Passage[]): Passage[] {
  const out: Passage[] = []
  for (const p of list) {
    const [before, gap] = out.slice(-2)
    if (before && gap && gap.meters < SHORT_M && before.kind === p.kind && before.grade === p.grade && before.drawn === p.drawn) {
      out.pop()
      before.to = p.to
      before.meters += gap.meters + p.meters
      before.parts.push(...gap.parts, ...p.parts)
    } else out.push(p)
  }
  return out
}

function glaciersOf(p: RouteProperties): Passage[] {
  const out: Passage[] = []
  for (const s of p.segments ?? []) {
    if (!s.glacier) continue
    const last = out[out.length - 1]
    if (last && s.from_km - last.to < ICE_JOIN_KM) {
      last.to = s.to_km
      last.meters += s.length_m
      last.parts.push(s)
    } else out.push({ kind: 'glacier', grade: null, from: s.from_km, to: s.to_km, meters: s.length_m, deg: null, parts: [s], drawn: false, very: [] })
  }
  return out.map(r => ({ ...r, deg: steepest(r.parts) }))
}

// les ressauts proches ne font qu'un passage, sur la carte et le profil comme dans la liste
export function steepOf(p: RouteProperties): Passage[] {
  const out: Passage[] = []
  for (const s of p.steep_passages ?? []) {
    const last = out[out.length - 1]
    if (last && s.from_km - last.to < STEEP_JOIN_KM) {
      last.to = Math.max(last.to, s.to_km)
      last.meters += s.length_m
      last.deg = Math.max(last.deg!, s.max_deg)
      last.very.push(...s.very_steep)
    } else out.push({ kind: 'steep', grade: null, from: s.from_km, to: s.to_km, meters: s.length_m, deg: s.max_deg, parts: [], drawn: false, very: [...s.very_steep] })
  }
  return out.map(s => ({ ...s, parts: touching(p.segments ?? [], s.from, s.to) }))
}

const ownLine = (s: Passage) => s.meters >= STEEP_MIN_M || s.deg! >= VERY_STEEP_DEG

// dans l'ordre du parcours ; au meme endroit, le terrain d'abord
export const passagesOf = (p: RouteProperties): Passage[] =>
  [...terrainOf(p), ...glaciersOf(p), ...steepOf(p).filter(ownLine)].sort((a, b) => a.from - b.from || Number(a.kind === 'steep') - Number(b.kind === 'steep'))

// ---- le plus difficile ----

// une seule echelle pour ranger : T1 a T6 valent 1 a 6, le reste s'y rapporte
const ALPINE = ['F', 'PD', 'AD', 'D', 'TD', 'ED']
function hardness({ kind, grade, deg }: Passage): number {
  if (kind === 'steep') return 5 + (deg! - 45) / 5
  const [, letter, n] = grade?.match(/^([TK])(\d)/) ?? []
  if (letter === 'T') return +n
  if (letter === 'K') return 5 + +n
  const alpine = ALPINE.indexOf(grade?.replace(/[+-]$/, '') ?? '')
  if (alpine >= 0) return 5 + alpine
  if (kind === 'via_ferrata') return 6
  return kind === 'offtrail' && deg != null ? deg / 10 : 0
}

export function hardest(list: Passage[]): Passage | null {
  let best: Passage | null = null, top = 0
  for (const p of list) {
    const h = hardness(p)
    if (h > top || (h === top && best && p.meters > best.meters)) [best, top] = [p, h]
  }
  return best
}

// ---- heures ----

// part de la duree ecoulee a ce km : les troncons du soleil la portent, sinon au prorata
export function shareAt(p: RouteProperties): (km: number) => number {
  const marks = [[0, 0], ...(p.sun?.segments ?? []).map(s => [(s.from_km + s.to_km) / 2, s.at]), [p.distance_km, 1]]
  return km => {
    const i = Math.max(1, marks.findIndex(m => m[0] >= km))
    const [[a, x], [b, y]] = km >= p.distance_km ? [marks[marks.length - 1], marks[marks.length - 1]] : [marks[i - 1], marks[i]]
    return b > a ? x + (y - x) * (km - a) / (b - a) : y
  }
}

// heures depuis le depart, null si la duree est inconnue
export function hoursAt(p: RouteProperties): ((km: number) => number) | null {
  const total = p.duration?.p50_h
  if (!total) return null
  const share = shareAt(p)
  return km => share(km) * total
}

// ---- alertes ----

export interface Alert {
  code: string          // celui du serveur, ou beyond, steep_short, night, old_data, computed
  km: number            // premier endroit concerne, le plus raide pour une pente
  meters?: number
  deg?: number
  detail?: string       // phrase du serveur
}

// la gravite d'abord : ce qui peut blesser, puis ce qui fausse l'itineraire, puis la qualite des donnees
const ORDER: string[] = [
  'beyond', 'beyond_profile', 'access_not_traced', 'profile_check_incomplete', 'steep_short', 'glacier', 'drawn_trace', 'user_zone', 'night', 'snow_possible', 'snow_image',
  'computed', 'trails_unknown', 'relief_incomplete', 'protected_area', 'protected_unknown', 'layer_unavailable', 'dem_fallback', 'coarse_relief', 'ungraded_trail', 'elevation_unknown', 'old_data',
]
// deja dits par une autre ligne : motifs hors profil, liste des passages (et steep_short), liste des itineraires
const TOLD = new Set(['no_route_in_profile', 'out_of_profile_alternative', 'steep_passages'])
const OLD_MONTHS = 12

const steepestOf = <T,>(list: T[], deg: (x: T) => number): T | undefined => list.reduce<T | undefined>((a, b) => a === undefined || deg(b) > deg(a) ? b : a, undefined)

// plus raide que le niveau, mais trop court pour sortir du profil
function beyondSlope(p: RouteProperties) {
  const at = steepestOf((p.segments ?? []).filter(s => s.beyond_profile_m), s => s.max_slope_deg ?? 0)
  return p.too_steep ? { km: at?.from_km ?? -1, meters: p.too_steep.length_m, deg: p.too_steep.max_deg } : null
}

// avant les troncons, le serveur ne gardait que la part sur glacier
const oldGlacier = (p: RouteProperties) => !p.segments?.length && p.glacier_pct ? { km: 0, meters: 10 * p.glacier_pct * p.distance_km } : null

export function alertsOf(result: ShownResult, route: RouteFeature, departure: number, today = new Date()): Alert[] {
  const p = route.properties
  const segments = p.segments ?? []
  const where = (test: (s: TrackSegment) => boolean) => {
    const found = segments.filter(test)
    return found.length ? { km: found[0].from_km, meters: found.reduce((s, x) => s + x.length_m, 0) } : null
  }
  const places: Record<string, { km: number; meters: number } | null> = {
    glacier: where(s => !!s.glacier) ?? oldGlacier(p), beyond_profile: beyondSlope(p), snow_possible: where(s => s.snow_likely), coarse_relief: where(s => s.relief === 'copernicus_30m'),
    ungraded_trail: where(s => s.kind === 'trail' && !s.grade && !isRoad(p, s)),
    drawn_trace: p.drawn_spans?.length ? { km: p.drawn_spans[0][0], meters: p.drawn_spans.reduce((s, [a, b]) => s + 1000 * (b - a), 0) } : null,
  }
  // le motif "pente" du hors profil le dit deja
  const told = (code: string) => TOLD.has(code) || code === 'beyond_profile' && !!p.out_of_profile?.some(r => r.reason === 'slope')
  const out: Alert[] = warningsOf(result, route).filter(w => !told(w.code)).map(w => ({ code: w.code, km: 0, detail: w.message, ...places[w.code] }))
  const has = (code: string) => out.some(a => a.code === code)
  if (p.out_of_profile?.length) out.push({ code: 'beyond', km: 0 })
  // le serveur ne previent qu'au-dela d'un seuil, la ligne contextuelle est due des le premier metre
  for (const code of ['glacier', 'snow_possible', 'coarse_relief', 'drawn_trace'] as const) if (!has(code) && places[code]) out.push({ code, ...places[code] })
  const short = steepOf(p).filter(s => !ownLine(s)), worst = steepestOf(short, s => s.deg!)
  if (worst) out.push({ code: 'steep_short', km: worst.from, meters: short.reduce((m, s) => m + s.meters, 0), deg: worst.deg! })
  const off = where(s => s.source === 'computed')
  if (off) out.push({ code: 'computed', ...off })
  const latest = latestDeparture(p)
  if (latest !== null) out.push({ code: 'night', km: latest < departure ? -1 : 0 })
  const osm = p.validity?.osm_date ?? result.validity?.osm_date
  if (osm && monthsSince(osm, today) >= OLD_MONTHS) out.push({ code: 'old_data', km: 0 })
  const rank = (a: Alert) => { const i = ORDER.indexOf(a.code); return i < 0 ? 2.5 : i }
  return out.sort((a, b) => rank(a) - rank(b) || a.km - b.km)
}

function monthsSince(date: string, today: Date): number {
  const d = new Date(date)
  return (today.getFullYear() - d.getFullYear()) * 12 + today.getMonth() - d.getMonth()
}
