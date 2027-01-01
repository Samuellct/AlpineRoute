// heure de depart : valeur d'office et champ de saisie
import type { Activity } from './types'

export const DEFAULT_DEPARTURE_H: Record<Activity, number> = { hiking: 8, alpinism: 5 }

// "08:30" <-> 8.5, pour <input type="time">
export function toTimeInput(h: number): string {
  const min = Math.round(h * 60)
  return `${String(Math.floor(min / 60)).padStart(2, '0')}:${String(min % 60).padStart(2, '0')}`
}

export function fromTimeInput(v: string): number | null {
  const [h, m] = v.split(':').map(Number)
  return Number.isFinite(h) && Number.isFinite(m) ? h + m / 60 : null
}
