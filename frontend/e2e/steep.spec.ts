import { test, expect } from '@playwright/test'
import type { RouteProperties } from '../src/types'
import tokens from '../src/design/tokens.json' with { type: 'json' }
import { calcMocks, calculate, chooseAlpinism, open, place, result } from './mocks'

const { steep, verySteep } = tokens.route

const PASSAGES = [
  { from_km: 1, to_km: 1.1, length_m: 100, max_deg: 61, on_trail: false, very_steep: [[1.04, 1.06]] },
  { from_km: 2, to_km: 2.02, length_m: 20, max_deg: 47, on_trail: true, very_steep: [] },
]

test('alpinisme : profil envoye, passages raides colores', async ({ page }) => {
  const bodies: { profile: Record<string, unknown> }[] = []
  await open(page, calcMocks(result({ steep_passages: PASSAGES }), bodies), { profile: null })
  await place(page)
  await page.getByRole('radio', { name: 'Alpinisme' }).click()
  await chooseAlpinism(page)
  await page.getByRole('button', { name: 'Calculer' }).click()
  await expect(page.getByText('Passages raides')).toHaveCount(2) // liste et legende
  expect(bodies[0].profile).toMatchObject({ activity: 'alpinism', max_grade: 6, glacier: true, climbing: true })

  const drawn = await page.evaluate(() => {
    const m = (window as unknown as { __map: { getSource(id: string): { getData(): Promise<{ features: { properties: { color: string } }[] }> } } }).__map
    return m.getSource('steep').getData()
  })
  expect(drawn.features.map(f => f.properties.color)).toEqual([steep, steep, verySteep])
})

test('partie dessinee en double trait, avec sa legende', async ({ page }) => {
  await open(page, calcMocks(result({ drawn_km: 1.5, drawn_spans: [[1, 2.5]] })))
  await calculate(page)
  await expect(page.getByText('Trace dessinée')).toBeVisible()
  const n = await page.evaluate(async () => {
    const m = (window as unknown as { __map: { getSource(id: string): { getData(): Promise<{ features: unknown[] }> } } }).__map
    return (await m.getSource('drawn').getData()).features.length
  })
  expect(n).toBe(1)
})

test('hors sentier en chevrons, hors profil en double trait', async ({ page }) => {
  const part = {
    length_m: 1000, grade: null, max_slope_deg: 30, beyond_profile_m: null, glacier: false,
    relief: 'lidar_1m', relief_edge: false, objective_hazards: 'not_assessed', snow_likely: false,
  } as const
  const segments: RouteProperties['segments'] = [
    { ...part, from_km: 0, to_km: 1, kind: 'trail', source: 'osm' }, { ...part, from_km: 1, to_km: 2, kind: 'offtrail', source: 'computed' },
  ]
  await open(page, calcMocks(result({ segments, out_of_profile: [{ reason: 'slope', km: 0.2 }] })))
  await calculate(page)
  const patterns = () => page.evaluate(async () => {
    const m = (window as unknown as { __map: { getSource(id: string): { getData(): Promise<{ features: { properties: { pattern: string } }[] }> } } }).__map
    return (await m.getSource('offtrail').getData()).features.map(f => f.properties.pattern)
  })
  await expect.poll(patterns).toEqual(['chevron-beyond'])
})

test('chaque activite garde ses reglages', async ({ page }) => {
  const bodies: { profile: Record<string, unknown> }[] = []
  await open(page, calcMocks(result(), bodies), { profile: { version: undefined, max_grade: 2, glacier: false, climbing: false } })
  await place(page)
  // un profil d'avant cette version est un profil de randonnee
  await expect(page.getByRole('radio', { name: 'Randonnée' })).toHaveAttribute('aria-checked', 'true')
  await page.getByRole('radio', { name: 'Alpinisme' }).click()
  await chooseAlpinism(page)
  await page.getByRole('radio', { name: 'Randonnée' }).click()
  await page.getByRole('button', { name: 'Calculer' }).click()
  await expect.poll(() => bodies.length).toBe(1)
  expect(bodies[0].profile).toMatchObject({ activity: 'hiking', max_grade: 2 })
})
