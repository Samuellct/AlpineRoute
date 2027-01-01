import { describe, expect, it } from 'vitest'
import { formatDuration, formatHour, latestDeparture, sunColor, sunPassages } from './sun'
import { fromTimeInput, toTimeInput } from './time'
import type { RouteProperties } from './types'

const base = { rank: 1, distance_km: 4, dplus_m: 0, dminus_m: 0, n_points: 2 }
const duration = { activity: 'hiking' as const, moving_h: 3, p25_h: 3.5, p50_h: 4, p75_h: 5, p90_h: 6.05 }
const daylight = { month: 7, sunrise_h: 6, sunset_h: 21 }
const sun = { slot_h: 0.5, segments: [{ from_km: 0, to_km: 2, at: 0.25, sun: Array.from({ length: 48 }, (_, i) => i / 48) }] }
const route: RouteProperties = { ...base, duration, daylight, sun }

describe('heures', () => {
  it.each([[8.5, '8 h 30'], [23.999, '0 h 00'], [25, '1 h 00'], [-1, '23 h 00']])('%s -> %s', (h, text) => expect(formatHour(h)).toBe(text))
  it.each([[0.5, '30 min'], [1.99, '2 h 00'], [5.17, '5 h 10'], [0.01, '0 min']])('duree %s -> %s', (h, text) => expect(formatDuration(h)).toBe(text))
  it('aller et retour du champ heure', () => {
    expect(fromTimeInput(toTimeInput(17.75))).toBe(17.75)
    expect(fromTimeInput('')).toBeNull()
  })
})

it('dernier depart : arrondi vers le plus tot', () => {
  expect(latestDeparture(route)).toBeCloseTo(14 + 5 / 6)
  expect(latestDeparture(base)).toBeNull()
})

describe('ensoleillement', () => {
  it('lit la demi-heure du passage', () => {
    const [p] = sunPassages(route, 9)
    expect(p.hour).toBe(10)
    expect(p.value).toBeCloseTo(20 / 48)
  })
  it('nuit, y compris le lendemain', () => {
    expect(sunPassages(route, 4)[0].value).toBeNull()
    expect(sunPassages(route, 23)[0].value).toBeNull()
  })
  it('rien sans donnees', () => expect(sunPassages(base, 9)).toEqual([]))
  it('couleurs', () => expect([null, 0, 1].map(sunColor)).toEqual(['#1a2230', '#5c6468', 'rgb(247, 207, 45)']))
})
