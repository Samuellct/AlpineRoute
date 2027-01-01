import { describe, expect, it } from 'vitest'
import type { HikerProfile, ShownResult } from '../types'
import { calcReducer, noCalc, type CalcAction, type CalcState } from './calc'
import { calcInput, emptyRequest, isStale, settingsOf } from './request'
import { initialDisplay, profileShown, resultShown, selectedIndex, type DisplayState } from './display'

const profile: HikerProfile = { activity: 'hiking', max_grade: 3, glacier: false, climbing: false }
const request = { ...emptyRequest(profile), start: { lng: 6.9, lat: 45.9 }, end: { lng: 7, lat: 46 } }
const result: ShownResult = { route: { type: 'Feature', geometry: { type: 'LineString', coordinates: [[6.9, 45.9, 1000], [7, 46, null]] },
  properties: { rank: 1, distance_km: 1, dplus_m: 0, dminus_m: 0, n_points: 2 } }, computation_time_s: 1 }
const start: CalcAction = { type: 'start', input: calcInput(request)!, settings: settingsOf(request, []) }
const play = (s: CalcState, ...actions: CalcAction[]) => actions.reduce(calcReducer, s)

describe('calcul', () => {
  it('ne part pas sans arrivee ni profil', () => {
    expect(calcInput({ ...request, end: null })).toBeNull()
    expect(calcInput({ ...request, profile: null })).toBeNull()
  })

  it('ignore les messages d\'un calcul remplace, annule ou efface', () => {
    const second = play(noCalc, start, { type: 'cancel' }, start)
    expect(play(second, { type: 'done', id: second.id - 1, result })).toBe(second)
    expect(play(second, { type: 'done', id: second.id, result }).result).toBe(result)
    for (const stop of [{ type: 'cancel' }, { type: 'clear' }] as const) {
      expect(play(second, stop, { type: 'done', id: second.id, result }).result).toBeNull()
    }
  })

  it('un itineraire enregistre arrete le suivi', () => {
    const shown = play(noCalc, start, { type: 'show', result, settings: settingsOf(request, []) })
    expect(shown).toMatchObject({ status: 'done', result })
    expect(play(shown, { type: 'failed', id: 1, error: 'x' })).toBe(shown)
  })
})

describe('resultat perime', () => {
  const zone = { id: 3, name: '', zone_type: 'serac', cost_multiplier: 2, geojson: {}, active: 1, created_at: '' }
  const then = settingsOf(request, [])
  it('suit les reglages et les zones, pas l\'heure', () => {
    expect(isStale(then, settingsOf({ ...request, departureHour: 4 }, []))).toBe(false)
    expect(isStale(then, settingsOf({ ...request, params: { ...request.params, month: 1 } }, []))).toBe(true)
    expect(isStale(then, settingsOf(request, [zone]))).toBe(true)
    expect(isStale(then, settingsOf(request, [{ ...zone, active: 0 }]))).toBe(false)
  })
  it('zones pas encore lues : rien a dire', () => {
    expect(isStale(settingsOf(request, undefined), settingsOf(request, [zone]))).toBe(false)
  })
})

it('un nouveau resultat repart du premier itineraire, fiche a l\'ecran', () => {
  const d: DisplayState = { ...initialDisplay, selected: { of: result, index: 2 }, editing: result }
  const next = { ...result }
  expect([selectedIndex(d, result), selectedIndex(d, next)]).toEqual([2, 0])
  expect([resultShown(d, result), resultShown(d, next), resultShown(d, null)]).toEqual([false, true, false])
  expect([profileShown(d, next), profileShown({ ...d, profileHidden: true }, next)]).toEqual([true, false])
})
