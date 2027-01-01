import { describe, expect, it } from 'vitest'
import { stepsOf } from './steps'
import type { Passage } from './passages'

const p = (kind: Passage['kind'], from: number, to: number, grade: string | null = null, drawn = false): Passage =>
  ({ kind, from, to, meters: Math.round(1000 * (to - from)), grade, deg: null, parts: [], drawn, very: [] })

describe('etapes du parcours', () => {
  it('sentiers de difficulte voisine ensemble, petits bouts avales', () => {
    const list = [p('road', 0, 1.1), p('trail', 1.1, 5.7, 'T1'), p('trail', 5.7, 6.9, 'T2'), p('trail', 6.9, 7.07), p('trail', 7.07, 7.4, 'T3'), p('trail', 7.4, 7.7, 'T4')]
    expect(stepsOf(list).map(s => s.of)).toEqual([[0], [1, 2, 3], [4, 5]])
  })
  it('le hors sentier et les traces ne se cachent pas dans un sentier', () => {
    const list = [p('trail', 0, 2, 'T2'), p('offtrail', 2, 2.1), p('trail', 2.1, 4, 'T2'), p('gpx', 4, 4.1, 'PD', true), p('offtrail', 4.1, 4.12)]
    expect(stepsOf(list).map(s => s.of)).toEqual([[0], [1], [2], [3, 4]])
  })
  it('glacier : dit par l etape qui y passe, sans etape a lui', () => {
    const list = [p('trail', 0, 6, 'T5'), p('glacier', 1, 6), p('steep', 2, 2.1), p('trail', 6, 8, 'T2')]
    expect(stepsOf(list).map(s => [s.of, s.ice])).toEqual([[[0], true], [[3], false]])
  })
})
