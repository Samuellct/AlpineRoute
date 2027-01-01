// passage a eviter : un couloir autour, envoye en zone interdite
import { cutter } from './steep'
import type { RouteFeature } from './types'

const HALF_WIDTH_M = 15, CLEAR_M = 40, SHORTEST_M = 5
const M_PER_DEG = 111_195

// couloir autour du passage, en zone interdite. Le depart et l'arrivee restent dehors, sinon rien ne peut partir
export function corridor(route: RouteFeature, { from, to }: { from: number; to: number }): GeoJSON.Polygon | null {
  const end = route.properties.distance_km
  const [a, b] = [Math.max(from, CLEAR_M / 1000), Math.min(to, end - CLEAR_M / 1000)]
  if ((b - a) * 1000 < SHORTEST_M) return null
  const line = cutter(route)(a, b).geometry.coordinates
  const east = M_PER_DEG * Math.cos(line[0][1] * Math.PI / 180)
  const pts = thin(line.map(([lon, lat]) => [(lon - line[0][0]) * east, (lat - line[0][1]) * M_PER_DEG]))
  const side = (sign: number) => pts.map(([x, y], i) => {
    const [p, q] = [pts[Math.max(0, i - 1)], pts[Math.min(pts.length - 1, i + 1)]]
    const len = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1
    return [x - sign * HALF_WIDTH_M * (q[1] - p[1]) / len, y + sign * HALF_WIDTH_M * (q[0] - p[0]) / len]
  })
  const ring = [...side(1), ...side(-1).reverse()].map(([x, y]) => [line[0][0] + x / east, line[0][1] + y / M_PER_DEG])
  return { type: 'Polygon', coordinates: [[...ring, ring[0]]] }
}

// un point tous les 20 m au moins : les dents de la grille feraient des boucles sur les bords
function thin(pts: number[][]): number[][] {
  const out = [pts[0]]
  for (const p of pts.slice(1, -1)) {
    const q = out[out.length - 1]
    if (Math.hypot(p[0] - q[0], p[1] - q[1]) >= 20) out.push(p)
  }
  return [...out, pts[pts.length - 1]]
}
