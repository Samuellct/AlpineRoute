import { expect, it } from 'vitest'
import { STEEP_COLORS, drawnLines, offtrailLines, steepLines, terrainLines } from './steep'
import type { RouteFeature, RouteProperties } from './types'

// un km plein nord, un point tous les 100 m
const STEP = 0.1 / 111.195
const route = (props: Partial<RouteProperties>): RouteFeature => ({
  type: 'Feature',
  geometry: { type: 'LineString', coordinates: Array.from({ length: 11 }, (_, i) => [6.9, 45 + i * STEP, 2000]) },
  properties: { rank: 1, distance_km: 1, dplus_m: 0, dminus_m: 0, n_points: 11, ...props },
})
const kmOf = (lat: number) => (lat - 45) / STEP / 10
const ends = (line: { geometry: { coordinates: number[][] } }) =>
  [line.geometry.coordinates[0], line.geometry.coordinates.at(-1)!].map(c => +kmOf(c[1]).toFixed(3))

const passage = { from_km: 0.25, to_km: 0.55, length_m: 300, max_deg: 60, on_trail: false, very_steep: [[0.3, 0.32]] }

it('coupe entre deux points, le rouge par-dessus l\'orange', () => {
  const { features } = steepLines(route({ steep_passages: [passage] }))
  expect(features.map(f => f.properties!.color)).toEqual([STEEP_COLORS.steep, STEEP_COLORS.very])
  expect(features.map(ends)).toEqual([[0.25, 0.55], [0.3, 0.32]])
})

it('ramene les km du serveur a la longueur dessinee', () => {
  const { features } = steepLines(route({ distance_km: 2, steep_passages: [passage] }))
  expect(ends(features[0])).toEqual([0.125, 0.275])
})

it('un morceau par nature de terrain, un seul trait sans troncons', () => {
  const part = { length_m: 500, grade: null, max_slope_deg: null, beyond_profile_m: null, glacier: false, relief: 'lidar_1m', relief_edge: false,
    objective_hazards: 'none_reported', snow_likely: false } as const
  const typed = route({ segments: [{ ...part, from_km: 0, to_km: 0.5, kind: 'trail', source: 'osm' }, { ...part, from_km: 0.5, to_km: 1, kind: 'offtrail', source: 'computed' }] })
  expect(terrainLines(typed).features.map(f => f.properties!.kind)).toEqual(['trail', 'offtrail'])
  expect(offtrailLines(typed).features.map(ends)).toEqual([[0.5, 1]])
  expect(terrainLines(route({})).features.map(ends)).toEqual([[0, 1]])
})

it('partie dessinee, meme hors profil', () => {
  expect(drawnLines(route({ drawn_spans: [[0, 0.5]], out_of_profile: [{ reason: 'drawn', km: 0.5 }] })).features).toHaveLength(1)
  expect(steepLines(null).features).toEqual([])
})
