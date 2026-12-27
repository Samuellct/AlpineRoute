// passages raides d'une trace -> morceaux de ligne a colorer
import type { RouteFeature } from './types'

// orange de 45 a 55 deg, rouge au-dela (memes seuils que le backend)
export const STEEP_COLORS = { steep: '#f97316', very: '#dc2626' }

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

export function steepLines(route: RouteFeature | null): GeoJSON.FeatureCollection<GeoJSON.LineString> {
  const passages = route?.properties.steep_passages ?? []
  if (!route || passages.length === 0) return { type: 'FeatureCollection', features: [] }
  const coords = route.geometry.coordinates.map(c => [c[0], c[1]])
  const km = cumulativeKm(coords)
  // les km du backend sont en projection Lambert, on ramene a la longueur de la ligne dessinee
  const scale = route.properties.distance_km > 0 ? km[km.length - 1] / route.properties.distance_km : 1
  const line = (from: number, to: number, color: string): GeoJSON.Feature<GeoJSON.LineString> => ({
    type: 'Feature',
    properties: { color },
    geometry: { type: 'LineString', coordinates: slice(coords, km, from * scale, to * scale) },
  })
  return {
    type: 'FeatureCollection',
    // le rouge en dernier, par-dessus l'orange
    features: [
      ...passages.map(p => line(p.from_km, p.to_km, STEEP_COLORS.steep)),
      ...passages.flatMap(p => p.very_steep.map(([a, b]) => line(a, b, STEEP_COLORS.very))),
    ],
  }
}
