// morceaux d'une trace a dessiner autrement : passages raides, parties dessinees, hors sentier
import { route as c } from './design/lines.gen.json'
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
type Lines = GeoJSON.FeatureCollection<GeoJSON.LineString>
const NONE: Lines = { type: 'FeatureCollection', features: [] }

// (de, a) en km, proprietes -> morceau de ligne
function cutter(route: RouteFeature) {
  const coords = coordsOf(route).map(c => [c[0], c[1]])
  const km = cumulativeKm(coords)
  // les km du backend sont en projection Lambert, on ramene a la longueur de la ligne dessinee
  const scale = route.properties.distance_km > 0 ? km[km.length - 1] / route.properties.distance_km : 1
  return (from: number, to: number, properties = {}): Line => ({
    type: 'Feature',
    properties,
    geometry: { type: 'LineString', coordinates: slice(coords, km, from * scale, to * scale) },
  })
}

export function drawnLines(route: RouteFeature | null): Lines {
  const spans = route?.properties.drawn_spans ?? []
  // un itineraire hors profil est deja en double trait
  if (!route || spans.length === 0 || route.properties.out_of_profile?.length) return NONE
  const cut = cutter(route)
  return { type: 'FeatureCollection', features: spans.map(([a, b]) => cut(a, b)) }
}

export function offtrailLines(route: RouteFeature | null): Lines {
  const spans = (route?.properties.segments ?? []).filter(s => s.kind === 'offtrail' && s.to_km > s.from_km)
  if (!route || spans.length === 0) return NONE
  const cut = cutter(route)
  const pattern = route.properties.out_of_profile?.length ? 'chevron-beyond' : 'chevron'
  return { type: 'FeatureCollection', features: spans.map(s => cut(s.from_km, s.to_km, { pattern })) }
}

export function steepLines(route: RouteFeature | null): Lines {
  const passages = route?.properties.steep_passages ?? []
  if (!route || passages.length === 0) return NONE
  const cut = cutter(route)
  return {
    type: 'FeatureCollection',
    // le plus raide par-dessus
    features: [
      ...passages.map(p => cut(p.from_km, p.to_km, { color: STEEP_COLORS.steep })),
      ...passages.flatMap(p => p.very_steep.map(([a, b]) => cut(a, b, { color: STEEP_COLORS.very }))),
    ],
  }
}
