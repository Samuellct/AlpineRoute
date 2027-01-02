import { describe, expect, it } from 'vitest'
import { corridor } from './corridor'
import { alertsOf, hardest, hoursAt, passagesOf } from './passages'
import type { RouteFeature, RouteProperties, TrackSegment } from './types'

const STEP = 0.1 / 111.195
const seg = (from_km: number, to_km: number, more: Partial<TrackSegment> = {}): TrackSegment => ({
  from_km, to_km, length_m: Math.round(1000 * (to_km - from_km)), kind: 'trail', source: 'osm', grade: 'T2', max_slope_deg: 20, beyond_profile_m: null,
  glacier: false, relief: 'lidar_1m', relief_edge: false, objective_hazards: 'none_reported', snow_likely: false, ...more,
})
const steep = (from_km: number, to_km: number, max_deg: number) =>
  ({ from_km, to_km, length_m: Math.round(1000 * (to_km - from_km)), max_deg, on_trail: false, very_steep: [] })
const route = (props: Partial<RouteProperties>): RouteFeature => ({
  type: 'Feature',
  geometry: { type: 'LineString', coordinates: Array.from({ length: 41 }, (_, i) => [6.9, 45 + i * STEP, 2000]) },
  properties: { rank: 1, distance_km: 4, dplus_m: 0, dminus_m: 0, n_points: 41, ...props },
})
const list = (props: Partial<RouteProperties>) => passagesOf(route(props).properties)

describe('passages', () => {
  it('regroupe les voisins de meme nature, le glacier a sa ligne', () => {
    const found = list({ segments: [seg(0, 1), seg(1, 2), seg(2, 3, { kind: 'offtrail', source: 'computed', grade: null, glacier: true, max_slope_deg: 38 }), seg(3, 4, { grade: 'T4' })] })
    expect(found.map(p => [p.kind, p.grade, p.from, p.to])).toEqual([['trail', 'T2', 0, 2], ['offtrail', null, 2, 3], ['glacier', null, 2, 3], ['trail', 'T4', 3, 4]])
    expect(found[0].meters).toBe(2000)
  })
  it('passages raides proches ensemble, les ressauts courts seulement s\'ils sont tres raides', () => {
    const found = list({ segments: [seg(0, 4)], steep_passages: [steep(1, 1.02, 47), steep(1.1, 1.12, 52), steep(2, 2.008, 49), steep(3, 3.008, 70)] })
    expect(found.filter(p => p.kind === 'steep').map(p => [p.from, p.to, p.meters, p.deg])).toEqual([[1, 1.12, 40, 52], [3, 3.008, 8, 70]])
    expect(found[1].parts[0].source).toBe('osm')
  })
  it('trace dessinee et trace relevee ne se confondent pas', () => {
    const gpx = (a: number, b: number, origin: 'drawn' | 'recorded') => seg(a, b, { kind: 'gpx', grade: 'PD', trace: { origin, file: 'x', added: null } })
    expect(list({ segments: [gpx(0, 1, 'recorded'), gpx(1, 2, 'drawn'), gpx(2, 3, 'drawn')] }).map(p => [p.from, p.to, p.drawn])).toEqual([[0, 1, false], [1, 3, true]])
  })
  it('une rue n\'est pas un sentier sans cotation', () => {
    const props = { segments: [seg(0, 1, { grade: null }), seg(1, 2, { grade: null })], sac_scale_segments: [{ from_km: 0, to_km: 1, sac_scale: 0 }, { from_km: 1, to_km: 2, sac_scale: 0, ungraded: true }] }
    expect(list(props).map(p => p.kind)).toEqual(['road', 'trail'])
  })
  it('itineraire d\'avant les troncons : pas de ligne inventee', () => expect(list({})).toEqual([]))
})

describe('le plus difficile', () => {
  it.each([
    ['cotation la plus haute', [seg(0, 1), seg(1, 2, { grade: 'T4' })], [], 'trail'],
    ['une pente de plus de 45 passe devant un T4', [seg(0, 2, { grade: 'T4' })], [steep(1, 1.1, 50)], 'steep'],
    ['un T6 passe devant 47', [seg(0, 2, { grade: 'T6' })], [steep(1, 1.1, 47)], 'trail'],
    ['une trace AD passe devant un T6', [seg(0, 1, { grade: 'T6' }), seg(1, 2, { kind: 'gpx', grade: 'AD+' })], [], 'gpx'],
  ] as const)('%s', (_, segments, steep_passages, kind) => {
    expect(hardest(list({ segments: [...segments], steep_passages: [...steep_passages] }))?.kind).toBe(kind)
  })
  it('rien de connu : rien', () => expect(hardest(list({ segments: [seg(0, 1, { grade: null, max_slope_deg: null })] }))).toBeNull())
})

it('heures : par les troncons du soleil, au prorata sinon', () => {
  const duration = { activity: 'hiking' as const, moving_h: 3, p25_h: 3.5, p50_h: 4, p75_h: 5, p90_h: 6 }
  expect(hoursAt(route({ duration }).properties)!(1)).toBeCloseTo(1)
  const sun = { slot_h: 0.5, segments: [{ from_km: 0, to_km: 2, at: 0.5, sun: [] }] }
  const at = hoursAt(route({ duration, sun }).properties)!
  expect([0, 1, 4].map(at)).toEqual([0, 2, 4])
  expect(hoursAt(route({}).properties)).toBeNull()
})

it('alertes : gravite, puis kilometre, sans redite', () => {
  const r = route({
    segments: [seg(0, 1, { snow_likely: true }), seg(1, 2, { glacier: true, kind: 'offtrail', source: 'computed', relief: 'copernicus_30m' })],
    out_of_profile: [{ reason: 'glacier', km: 1 }], validity: undefined,
    warnings: [{ code: 'snow_possible', message: 'Neige.' }, { code: 'steep_passages', message: 'x' }, { code: 'glacier', message: 'Glacier.' }],
  })
  const validity = { profile: null, month: 7, snow_rule: '', edition: null, relief: null, osm_date: '2026-12-23', glaciers: null, elevation_source: '' }
  const codes = (today: Date) => alertsOf({ route: r, computation_time_s: 1, validity, warnings: [{ code: 'no_route_in_profile', message: 'x' }] }, r, 8, today).map(a => a.code)
  expect(codes(new Date(2027, 0, 1))).toEqual(['beyond', 'glacier', 'snow_possible', 'computed', 'coarse_relief'])
  expect(codes(new Date(2028, 0, 1))).toContain('old_data')
})

describe('rien de tu sur la fiche', () => {
  const told = (props: Partial<RouteProperties>) => { const r = route(props); return alertsOf({ route: r, computation_time_s: 1 }, r, 8) }
  const off = (from: number, to: number, deg: number, beyond: number | null) => seg(from, to, { kind: 'offtrail', source: 'computed', grade: null, max_slope_deg: deg, beyond_profile_m: beyond })
  const beyond = { too_steep: { length_m: 57, longest_m: 19, max_deg: 42 }, warnings: [{ code: 'beyond_profile', message: 'x' }] }
  it('plus raide que le niveau, trop court pour sortir du profil : dit, au plus raide', () => {
    const found = told({ ...beyond, segments: [seg(0, 1), off(1, 1.1, 33, 20), seg(1.1, 2), off(2, 2.1, 42, 37), seg(2.1, 4)] })
    expect(found[0]).toMatchObject({ code: 'beyond_profile', km: 2, meters: 57, deg: 42 })
  })
  it('pas deux fois quand la pente met deja hors profil', () => {
    const codes = (reason: 'slope' | 'glacier') => told({ ...beyond, out_of_profile: [{ reason, km: 0.1 }] }).map(a => a.code)
    expect(codes('slope')).toEqual(['beyond'])
    expect(codes('glacier')).toEqual(['beyond', 'beyond_profile'])
  })
  it('ressaut court sous 55 deg : pas de passage, mais une alerte', () => {
    const props = { segments: [seg(0, 4)], steep_passages: [steep(1, 1.005, 47), steep(2, 2.012, 54)], warnings: [{ code: 'steep_passages', message: 'x' }] }
    expect(list(props).some(p => p.kind === 'steep')).toBe(false)
    expect(told(props)).toMatchObject([{ code: 'steep_short', km: 2, meters: 17, deg: 54 }])
    expect(told({ segments: [seg(0, 4)], steep_passages: [steep(1, 1.02, 47)] })).toEqual([])
  })
  it('ancien itineraire : la part sur glacier suffit a le dire', () => {
    expect(told({ glacier_pct: 97.8 })).toMatchObject([{ code: 'glacier', meters: 3912 }])
    expect(told({ glacier_pct: 97.8, segments: [seg(0, 4)] })).toEqual([])
    expect(told({ glacier_pct: 0 })).toEqual([])
  })
})

describe('couloir a eviter', () => {
  it('30 m de large, autour du passage seulement', () => {
    const ring = corridor(route({}), { from: 1, to: 2 })!.coordinates[0]
    const lats = ring.map(c => (c[1] - 45) * 111_195), lons = ring.map(c => (c[0] - 6.9) * 111_195 * Math.cos(45 * Math.PI / 180))
    expect([Math.min(...lats), Math.max(...lats)].map(Math.round)).toEqual([1000, 2000])
    expect(Math.max(...lons) - Math.min(...lons)).toBeCloseTo(30, 0)
    expect(ring[0]).toEqual(ring.at(-1))
  })
  it('laisse le depart dehors, et renonce colle au point', () => {
    const ring = corridor(route({}), { from: 0, to: 1 })!.coordinates[0]
    expect(Math.round(Math.min(...ring.map(c => (c[1] - 45) * 111_195)))).toBe(40)
    expect(corridor(route({}), { from: 0, to: 0.03 })).toBeNull()
  })
})
