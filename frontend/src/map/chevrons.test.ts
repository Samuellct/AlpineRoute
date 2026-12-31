import { describe, expect, it } from 'vitest'
import { chevronMarks } from './chevrons'

const line = (...coordinates: number[][]) => ({
  type: 'Feature' as const, properties: { pattern: 'chevron' }, geometry: { type: 'LineString' as const, coordinates },
})
const all = (...features: ReturnType<typeof line>[]) => ({ type: 'FeatureCollection' as const, features })

describe('chevrons du hors sentier', () => {
  const at = (z: number, ...l: ReturnType<typeof line>[]) => chevronMarks(all(...l), z).features
  it('meme pas en pixels a tous les zooms', () => {
    const n = at(13, line([6.9, 45.9], [6.95, 45.9])).length
    expect(at(14, line([6.9, 45.9], [6.95, 45.9])).length / n).toBeCloseTo(2, 1)
  })
  it('pas de trou entre deux troncons qui se suivent', () => {
    const cut = at(13, line([6.9, 45.9], [6.913, 45.9]), line([6.913, 45.9], [6.95, 45.9]))
    expect(cut.map(f => f.geometry.coordinates[0].toFixed(5)))
      .toEqual(at(13, line([6.9, 45.9], [6.95, 45.9])).map(f => f.geometry.coordinates[0].toFixed(5)))
  })
  it('pointe vers la suite du trace', () => {
    expect(at(13, line([6.9, 45.9], [6.95, 45.9]))[0].properties?.turn).toBeCloseTo(0)
    expect(at(13, line([6.9, 45.9], [6.9, 45.95]))[0].properties?.turn).toBeCloseTo(-90)
  })
})
