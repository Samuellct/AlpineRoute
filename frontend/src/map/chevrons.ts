// chevrons du hors sentier : un tous les STEP px a l'ecran, sans trou d'un troncon a l'autre
import type { Map } from 'maplibre-gl'
import { chevron } from '../design/icons.json'
import { route } from '../design/lines.gen.json'
import { RATIO, draw } from './picto'

const STEP = 18
const SMOOTH = 4    // px, en dessous c'est du bruit de grille : la pointe suit la direction generale

type Lines = GeoJSON.FeatureCollection<GeoJSON.LineString>
type Marks = GeoJSON.FeatureCollection<GeoJSON.Point>
type Px = [number, number]

const toPx = ([lon, lat]: number[], size: number): Px =>
  [(lon + 180) / 360 * size, (0.5 - Math.log(Math.tan(Math.PI / 4 + lat * Math.PI / 360)) / (2 * Math.PI)) * size]
const toLonLat = ([x, y]: Px, size: number) =>
  [x / size * 360 - 180, Math.atan(Math.sinh(Math.PI * (1 - 2 * y / size))) * 180 / Math.PI]

// douglas-peucker
function simplify(pts: Px[]): Px[] {
  const [a, b] = [pts[0], pts[pts.length - 1]]
  const len = Math.hypot(b[0] - a[0], b[1] - a[1])
  let far = 0, at = 0
  for (let i = 1; i < pts.length - 1; i++) {
    const [x, y] = [pts[i][0] - a[0], pts[i][1] - a[1]]
    const d = len ? Math.abs(x * (b[1] - a[1]) - y * (b[0] - a[0])) / len : Math.hypot(x, y)
    if (d > far) [far, at] = [d, i]
  }
  if (far < SMOOTH) return [a, b]
  return [...simplify(pts.slice(0, at + 1)).slice(0, -1), ...simplify(pts.slice(at))]
}

export function chevronMarks(lines: Lines, zoom: number): Marks {
  const size = 512 * 2 ** zoom
  const features: Marks['features'] = []
  let next = STEP / 2
  for (const { geometry, properties } of lines.features) {
    const pts = simplify(geometry.coordinates.map(c => toPx(c, size)))
    for (let i = 1; i < pts.length; i++) {
      const [a, b] = [pts[i - 1], pts[i]]
      const len = Math.hypot(b[0] - a[0], b[1] - a[1])
      for (; next < len; next += STEP) {
        const p: Px = [a[0] + (b[0] - a[0]) * next / len, a[1] + (b[1] - a[1]) * next / len]
        features.push({
          type: 'Feature',
          properties: { ...properties, turn: Math.atan2(b[1] - a[1], b[0] - a[0]) * 180 / Math.PI },
          geometry: { type: 'Point', coordinates: toLonLat(p, size) },
        })
      }
      next -= len
    }
  }
  return { type: 'FeatureCollection', features }
}

export function addChevrons(map: Map) {
  for (const [id, color] of [['chevron', route.line], ['chevron-beyond', route.beyond]]) {
    map.addImage(id, draw(chevron, 19, color, 1.4, 14), { pixelRatio: RATIO })
  }
}
