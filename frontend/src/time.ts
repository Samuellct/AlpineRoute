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

// une image de neige ne vaut que pour une sortie proche : jours de ce mois parmi les 15 qui viennent, null sinon
const NEAR_DAYS = 15
export function nearDays(month: number, today = new Date()): { min: string; max: string } | null {
  const days = Array.from({ length: NEAR_DAYS + 1 }, (_, i) => new Date(today.getFullYear(), today.getMonth(), today.getDate() + i))
    .filter(d => d.getMonth() + 1 === month)
    .map(d => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`)
  return days.length ? { min: days[0], max: days[days.length - 1] } : null
}
export function isNear(day: string | undefined, month: number): boolean {
  const near = nearDays(month)
  return !!day && !!near && day >= near.min && day <= near.max
}
