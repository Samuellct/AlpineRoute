// couleur du trace : un seul bleu, ou du clair au fonce selon l'altitude si on la demande
// orange et rouge restent aux passages raides et au hors profil
import { route } from './design/lines.gen.json'
import { mix } from './design/mix'
import type { Coord3D } from './types'

export const ALTITUDE_RAMP = [route.low, route.high]

export function altitudeRange(coords: Coord3D[]): [number, number] | null {
  const known = coords.map(c => c[2]).filter((e): e is number => e != null)
  return known.length ? [Math.min(...known), Math.max(...known)] : null
}

// arrets [part de la longueur, couleur], 100 au plus
export function altitudeStops(coords: Coord3D[]): [number, string][] {
  const range = altitudeRange(coords)
  const dist = [0]
  for (let i = 1; i < coords.length; i++) {
    dist.push(dist[i - 1] + Math.hypot(coords[i][0] - coords[i - 1][0], coords[i][1] - coords[i - 1][1]))
  }
  const total = dist[dist.length - 1]
  if (!range || range[1] - range[0] < 1 || total === 0) return [[0, route.line], [1, route.line]]
  const color = (z: number | null) => z == null ? route.unknown : mix(route.low, route.high, (z - range[0]) / (range[1] - range[0]))
  const step = Math.max(1, Math.ceil(coords.length / 99))
  const stops: [number, string][] = []
  for (let i = 0; i < coords.length; i += step) {
    const at = dist[i] / total
    // maplibre refuse deux arrets a la meme place
    if (!stops.length || at > stops[stops.length - 1][0]) stops.push([at, color(coords[i][2])])
  }
  if (stops[stops.length - 1][0] < 1) stops.push([1, color(coords[coords.length - 1][2])])
  return stops
}
