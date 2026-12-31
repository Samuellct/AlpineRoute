import { describe, expect, it } from 'vitest'
import { initialState, isStale, reducer, type Action, type AppState } from './app'
import type { HikerProfile, ShownResult } from '../types'

const profile: HikerProfile = { activity: 'hiking', max_grade: 3, glacier: false, climbing: false }
const result = { route: null, computation_time_s: 1 } as ShownResult
const play = (state: AppState, ...actions: Action[]) => actions.reduce(reducer, state)
const ready = play(initialState,
  { type: 'SET_START_POINT', point: { lng: 6.9, lat: 45.9 } },
  { type: 'SET_END_POINT', point: { lng: 7, lat: 46 } },
  { type: 'SET_HIKER_PROFILE', profile })

describe('calcul', () => {
  it('ne part pas sans arrivee ni profil', () => {
    expect(play(initialState, { type: 'CALC_START' }).calcStatus).toBe('idle')
  })

  it('ignore les messages d\'un calcul remplace', () => {
    const second = play(ready, { type: 'CALC_START' }, { type: 'CALC_CANCEL' }, { type: 'CALC_START' })
    const late = play(second, { type: 'CALC_DONE', calcId: second.calcId - 1, result })
    expect(late).toBe(second)
    expect(play(second, { type: 'CALC_DONE', calcId: second.calcId, result }).routeResult).toBe(result)
  })

  it('part tout seul quand le profil manquait', () => {
    const asked = play({ ...ready, hikerProfile: null }, { type: 'OPEN_HIKER_DIALOG', activity: 'hiking', thenCalc: true })
    expect(play(asked, { type: 'SET_HIKER_PROFILE', profile }).calcStatus).toBe('running')
    expect(play(asked, { type: 'CLOSE_HIKER_DIALOG' }, { type: 'SET_HIKER_PROFILE', profile }).calcStatus).toBe('idle')
  })

  it('un reglage change perime le resultat, l\'heure de depart non', () => {
    const running = play(ready, { type: 'CALC_START' })
    const done = play(running, { type: 'CALC_DONE', calcId: running.calcId, result })
    expect(isStale(done)).toBe(false)
    expect(isStale(play(done, { type: 'SET_DEPARTURE', hour: 4 }))).toBe(false)
    const january = play(done, { type: 'SET_PARAMS', params: { month: 1 } })
    expect(isStale(january)).toBe(true)
    expect(isStale(play(january, { type: 'SET_PARAMS', params: { month: 7 } }))).toBe(false)
  })
})

it('reinitialiser garde le profil et la carte, pas la demande', () => {
  const s = play(ready, { type: 'SET_BASEMAP', basemap: 'satellite' }, { type: 'CALC_START' }, { type: 'RESET' })
  expect(s).toMatchObject({ startPoint: null, routeResult: null, calcStatus: 'idle', basemap: 'satellite', hikerProfile: profile })
})
