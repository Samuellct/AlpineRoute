import { beforeEach, describe, expect, it, vi } from 'vitest'
import { requestOf } from './saved'
import saved from '../../e2e/fixtures/route.json'
import type { HikerProfile, RouteDetail } from '../types'
import { emptyRequest, fromHash, toHash } from './request'

const hiking: HikerProfile = { activity: 'hiking', max_grade: 3, glacier: false, climbing: false }
const base = emptyRequest(hiking)
const full = { ...base, start: { lat: 45.9237, lng: 6.8694 }, end: { lat: 45.8786, lng: 6.8873 } }

beforeEach(() => vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => {} }))

describe('adresse', () => {
  it('rien tant que rien n\'est demande', () => expect(toHash(base)).toBe(''))

  it('aller et retour', () => {
    const r = { ...full, departureHour: 5.5, params: { month: 9, acclimatized: false, n_alternatives: 0 } }
    expect(toHash(full)).toBe('#start=45.92370,6.86940&end=45.87860,6.88730&activity=hiking&month=7&time=08:00')
    expect(fromHash(toHash(r), base)).toEqual(r)
    expect(fromHash(toHash(full), base)).toEqual(full)
    expect(fromHash('', base)).toEqual(base)
  })

  it('ce qui est hors bornes est ignore', () => {
    const r = fromHash('#start=145,6&end=45.9,x&activity=vol&month=13&time=25:00&alternatives=99', base)
    expect(r).toEqual(base)
    expect(fromHash('#start=<img>&month=-1&month=2', base)).toEqual(base)
  })

  it('un lien d\'alpinisme n\'accorde aucun niveau', () => {
    expect(fromHash('#activity=alpinism&start=45.9,6.9', base)).toMatchObject({ activity: 'alpinism', profile: null })
  })
})

describe('itineraire enregistre', () => {
  const validity = { profile: { activity: 'alpinism', max_grade: 5, glacier: true, climbing: false, max_slope_deg: 45, max_step_m: 30 } }
  const detail = { ...saved, season_month: 9, acclimatized: 0 } as unknown as RouteDetail

  it('rend points, mois et profil', () => {
    const d = { ...detail, geojson: { ...detail.geojson!, properties: { ...detail.geojson!.properties, validity } } } as unknown as RouteDetail
    expect(requestOf(d, base)).toMatchObject({
      start: { lat: saved.start_lat, lng: saved.start_lon }, end: { lat: saved.end_lat, lng: saved.end_lon },
      params: { month: 9, acclimatized: false, n_alternatives: 2 }, activity: 'alpinism', profile: validity.profile,
    })
  })
  it('garde le profil courant quand il n\'en porte pas', () => {
    expect(requestOf(detail, base)).toMatchObject({ activity: 'hiking', profile: hiking })
  })
})
