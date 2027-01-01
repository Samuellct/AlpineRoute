// nom d'un point : le lieu choisi, sinon ses coordonnees
import type { MarkerPoint } from './types'

export const placeText = (p: MarkerPoint | null): string =>
  p ? p.name ?? `${p.lat.toFixed(5)}, ${p.lng.toFixed(5)}` : ''

const SEP = ' - '
const short = (p: MarkerPoint) => p.name ?? pointText(p.lat, p.lng)
const pointText = (lat: number, lng: number) => `${lat.toFixed(3)}, ${lng.toFixed(3)}`

// nom garde dans l'historique, des qu'un des deux bouts est un lieu
export const tripName = (a: MarkerPoint, b: MarkerPoint): string | undefined =>
  a.name || b.name ? short(a) + SEP + short(b) : undefined
export const tripPoints = (r: { start_lat: number; start_lon: number; end_lat: number; end_lon: number }): string =>
  pointText(r.start_lat, r.start_lon) + SEP + pointText(r.end_lat, r.end_lon)

// l'inverse : les lieux, sans les coordonnees
export function placesOf(name: string | null | undefined): (string | undefined)[] {
  const parts = name?.split(SEP) ?? []
  return parts.length === 2 ? parts.map(p => /^-?\d+\.\d{3}, -?\d+\.\d{3}$/.test(p) ? undefined : p) : []
}
