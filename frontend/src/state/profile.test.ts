import { beforeEach, expect, it, vi } from 'vitest'
import { draftFor, parseProfile, profileFor, saveProfile } from './profile'

const store = new Map<string, string>()
beforeEach(() => {
  store.clear()
  vi.stubGlobal('localStorage', { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => store.set(k, v) })
})
const alpine = { activity: 'alpinism' as const, max_grade: 5, glacier: true, climbing: true }

it('chaque activite garde ses reglages', () => {
  const hiking = { activity: 'hiking' as const, max_grade: 3, glacier: false, climbing: false, max_slope_deg: 25, pace: 0.8 }
  saveProfile(hiking)
  saveProfile({ ...alpine, max_slope_deg: 50, max_step_m: 0, avoid_glacier: false })
  expect(profileFor('hiking')).toEqual(hiking)
  expect(profileFor('alpinism')).toMatchObject({ max_slope_deg: 50, max_step_m: 0, avoid_glacier: false })
})

it('un niveau d\'alpinisme sans pente ni hauteur est redemande, prerempli prudemment', () => {
  saveProfile(alpine)
  expect(profileFor('alpinism')).toBeNull()
  expect(draftFor('alpinism')).toEqual({ ...alpine, max_slope_deg: 45, max_step_m: 30 })
})

it('rien hors bornes, et pas de glacier neutre sans glacier', () => {
  expect(parseProfile({ ...alpine, glacier: false, avoid_glacier: false, max_slope_deg: 90, pace: 9 })).toEqual({ ...alpine, glacier: false })
})
