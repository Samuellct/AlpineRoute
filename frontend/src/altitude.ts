// couleur du trace : un seul bleu, ou du clair au fonce selon l'altitude si on la demande
// orange et rouge restent aux passages raides et au hors profil
import type { Coord3D } from './types'

export const ROUTE_COLOR = '#1d4ed8'
export const ALTITUDE_RAMP = ['#bae6fd', '#1e1b4b'] as const

export function altitudeRange(coords: Coord3D[]): [number, number] | null {
  const known = coords.map(c => c[2]).filter((e): e is number => e != null)
  return known.length ? [Math.min(...known), Math.max(...known)] : null
}

function mix(t: number): string {
  const rgb = (hex: string) => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16))
  const [a, b] = ALTITUDE_RAMP.map(rgb)
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(', ')})`
}

// arrets [part de la longueur, couleur], 100 au plus
export function altitudeStops(coords: Coord3D[]): [number, string][] {
  const range = altitudeRange(coords)
  const dist = [0]
  for (let i = 1; i < coords.length; i++) {
    dist.push(dist[i - 1] + Math.hypot(coords[i][0] - coords[i - 1][0], coords[i][1] - coords[i - 1][1]))
  }
  const total = dist[dist.length - 1]
  if (!range || range[1] - range[0] < 1 || total === 0) return [[0, ROUTE_COLOR], [1, ROUTE_COLOR]]
  const color = (z: number | null) => z == null ? '#9ca3af' : mix((z - range[0]) / (range[1] - range[0]))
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
