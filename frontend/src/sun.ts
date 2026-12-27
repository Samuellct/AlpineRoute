// heure de passage et ensoleillement le long de l'itineraire
// le backend donne une valeur par troncon et par demi-heure, changer l'heure de depart ne recalcule rien
import type { Activity, RouteProperties, SunSegment } from './types'

export const DEFAULT_DEPARTURE_H: Record<Activity, number> = { hiking: 8, alpinism: 5 }

export function formatHour(h: number): string {
  const min = Math.round((((h % 24) + 24) % 24) * 60) % 1440
  return `${Math.floor(min / 60)} h ${String(min % 60).padStart(2, '0')}`
}

// "08:30" <-> 8.5, pour <input type="time">
export function toTimeInput(h: number): string {
  const min = Math.round(h * 60)
  return `${String(Math.floor(min / 60)).padStart(2, '0')}:${String(min % 60).padStart(2, '0')}`
}

export function fromTimeInput(v: string): number | null {
  const [h, m] = v.split(':').map(Number)
  return Number.isFinite(h) && Number.isFinite(m) ? h + m / 60 : null
}

// 5.17 -> "5 h 10", arrondi a 5 min sous 2 h, a 10 min au-dela
export function formatDuration(hours: number): string {
  const step = hours < 2 ? 5 : 10
  const min = Math.round((hours * 60) / step) * step
  return min < 60 ? `${min} min` : `${Math.floor(min / 60)} h ${String(min % 60).padStart(2, '0')}`
}

// depart le plus tardif pour arriver avant la nuit meme si la sortie s'allonge ; negatif = la veille
export function latestDeparture(p: RouteProperties): number | null {
  if (!p.duration || !p.daylight) return null
  return Math.floor((p.daylight.sunset_h - p.duration.p90_h) * 6) / 6     // 10 min pres, au plus tot
}

export interface SunPassage {
  segment: SunSegment
  hour: number          // heure locale a mi-troncon, au-dela de 24 = le lendemain
  value: number | null  // 0 a 1 ; null = nuit
}

export function sunPassages(p: RouteProperties, departure: number): SunPassage[] {
  const { sun, daylight, duration } = p
  if (!sun || !daylight || !duration) return []
  const total = duration.p50_h
  return sun.segments.map(segment => {
    const hour = departure + segment.at * total
    const h = hour % 24
    const night = h < daylight.sunrise_h || h > daylight.sunset_h
    // la demi-heure la plus proche
    const slot = Math.round(h / sun.slot_h) % segment.sun.length
    return { segment, hour, value: night ? null : segment.sun[slot] }
  })
}

// nuit, ombre, puis du jaune sourd au jaune vif
export function sunColor(value: number | null): string {
  if (value === null) return '#0b1120'
  if (value <= 0) return '#334155'
  const t = Math.min(1, value)
  const mix = (a: number, b: number) => Math.round(a + (b - a) * t)
  return `rgb(${mix(133, 253)}, ${mix(105, 224)}, ${mix(50, 71)})`
}
