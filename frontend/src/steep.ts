// morceaux d'une trace a dessiner autrement : terrain, passages raides, parties dessinees, hors sentier
import { route as c } from './design/lines.gen.json'
import { steepOf, terrainOf } from './passages'
import { coordsOf } from './types'
import type { RouteFeature } from './types'

// brun-orange de 45 a 55 deg, bordeaux au-dela (memes seuils que le backend)
export const STEEP_COLORS = { steep: c.steep, very: c.verySteep }

function cumulativeKm(coords: number[][]): number[] {
  const out = [0]
  for (let i = 1; i < coords.length; i++) {
    const [lo1, la1] = coords[i - 1]
    const [lo2, la2] = coords[i]
    const x = (lo2 - lo1) * Math.cos(((la1 + la2) / 2) * Math.PI / 180)
    out.push(out[i - 1] + Math.hypot(x, la2 - la1) * 111.195)
  }
  return out
}

function slice(coords: number[][], km: number[], from: number, to: number): number[][] {
  const at = (d: number) => {
    let i = km.findIndex(k => k >= d)
    if (i < 0) i = km.length - 1
    if (i === 0) return coords[0]
    const t = km[i] > km[i - 1] ? (d - km[i - 1]) / (km[i] - km[i - 1]) : 0
    return [0, 1].map(j => coords[i - 1][j] + t * (coords[i][j] - coords[i - 1][j]))
  }
  return [at(from), ...coords.filter((_, i) => km[i] > from && km[i] < to), at(to)]
}

type Line = GeoJSON.Feature<GeoJSON.LineString>
export type Lines = GeoJSON.FeatureCollection<GeoJSON.LineString>
export const collection = (features: Line[]): Lines => ({ type: 'FeatureCollection', features })

// les km du serveur sont en projection Lambert : km de chaque point, ramenes a sa mesure
export function kmAlong(route: RouteFeature): number[] {
  const km = cumulativeKm(coordsOf(route).map(p => [p[0], p[1]]))
  const scale = km[km.length - 1] > 0 && route.properties.distance_km > 0 ? route.properties.distance_km / km[km.length - 1] : 1
  return km.map(k => k * scale)
}

// (de, a) en km, proprietes -> morceau de ligne
export function cutter(route: RouteFeature) {
  const coords = coordsOf(route).map(p => [p[0], p[1]])
  const km = kmAlong(route)
  return (from: number, to: number, properties = {}): Line => ({
    type: 'Feature', properties, geometry: { type: 'LineString', coordinates: slice(coords, km, from, to) },
  })
}

// un morceau par nature de terrain ; un itineraire d'avant les troncons reste d'un seul trait
export function terrainLines(route: RouteFeature | null): Lines {
  if (!route) return collection([])
  const cut = cutter(route)
  const terrain = terrainOf(route.properties).filter(p => p.to > p.from)
  return collection(terrain.length ? terrain.map(p => cut(p.from, p.to, { kind: p.kind }))
    : [cut(0, route.properties.distance_km, { kind: 'trail' })])
}

// relief a 30 m : pente moins precise
export function coarseLines(route: RouteFeature | null): Lines {
  const spans = (route?.properties.segments ?? []).filter(s => s.relief === 'copernicus_30m' && s.to_km > s.from_km)
  if (!route || !spans.length) return collection([])
  const cut = cutter(route)
  return collection(spans.map(s => cut(s.from_km, s.to_km)))
}

export function drawnLines(route: RouteFeature | null): Lines {
  const spans = route?.properties.drawn_spans ?? []
  if (!route || spans.length === 0) return collection([])
  const cut = cutter(route)
  return collection(spans.map(([a, b]) => cut(a, b)))
}

export const offtrailLines = (route: RouteFeature | null): Lines =>
  collection(terrainLines(route).features.filter(f => f.properties?.kind === 'offtrail'))

export function steepLines(route: RouteFeature | null): Lines {
  if (!route) return collection([])
  const cut = cutter(route), passages = steepOf(route.properties)
  // le plus raide par-dessus
  return collection([
    ...passages.map(p => cut(p.from, p.to, { color: STEEP_COLORS.steep })),
    ...passages.flatMap(p => p.very.map(([a, b]) => cut(a, b, { color: STEEP_COLORS.very }))),
  ])
}
