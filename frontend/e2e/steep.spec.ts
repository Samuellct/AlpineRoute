import { test, expect } from '@playwright/test'
import type { Page, Route } from '@playwright/test'
import tokens from '../src/design/tokens.json' with { type: 'json' }
import { alert, calcMocks, calculate, chooseAlpinism, detail, history, json, open, openAside, openSaved, part, passage, place, result } from './mocks'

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
  await expect(passage(page, /^.*Passage (clé|raide)/)).toHaveCount(2)
  expect(bodies[0].profile).toMatchObject({ activity: 'alpinism', max_grade: 6, glacier: true, climbing: true })

  const drawn = await page.evaluate(() => {
    const m = (window as unknown as { __map: { getSource(id: string): { getData(): Promise<{ features: { properties: { color: string } }[] }> } } }).__map
    return m.getSource('steep').getData()
  })
  expect(drawn.features.map(f => f.properties.color)).toEqual([steep, steep, verySteep])
})

const shapes = (page: Page, source: string) => page.evaluate(async id => {
  const m = (window as unknown as { __map: { getSource(id: string): { getData(): Promise<{ features: { properties: Record<string, unknown> }[] }> } } }).__map
  return (await m.getSource(id).getData()).features.map(f => f.properties)
}, source)

test('partie dessinee en double trait, avec son alerte et sa legende', async ({ page }) => {
  await open(page, calcMocks(result({ drawn_km: 1.5, drawn_spans: [[1, 2.5]] })))
  await calculate(page)
  await openAside(page)
  await expect(page.getByText('Trace dessinée sur 1,5 km')).toBeVisible()
  expect(await shapes(page, 'drawn')).toHaveLength(1)
  await page.getByRole('button', { name: 'Calques' }).click()
  await expect(page.getByRole('complementary', { name: 'Calques' }).getByText('Trace dessinée')).toBeVisible()
})

test('une couche par nature, relief a 30 m en halo', async ({ page }) => {
  const segments = [part(0, 1), part(1, 2, { kind: 'offtrail', source: 'computed', grade: null, relief: 'copernicus_30m' }), part(2, 3, { kind: 'gpx', source: 'library', grade: 'PD' })]
  await open(page, calcMocks(result({ segments, out_of_profile: [{ reason: 'slope', km: 0.2 }] })))
  await calculate(page)
  await openAside(page)
  await expect(page.getByText('Relief à 30 m sur 1,0 km')).toBeVisible()
  expect((await shapes(page, 'route')).map(p => p.kind)).toEqual(['trail', 'offtrail', 'gpx'])
  expect((await shapes(page, 'offtrail-marks')).length).toBeGreaterThan(0)
  expect(await shapes(page, 'coarse')).toHaveLength(1)
})

test('toucher le trace ouvre le passage, l\'eviter puis recalculer en fait une zone', async ({ page }) => {
  const calls: string[] = []
  const zones: { name: string; zone_type: string; geojson: { type: string } }[] = []
  const segments = [part(0, 2), part(2, 3.72, { kind: 'offtrail', source: 'computed', grade: null, max_slope_deg: 41 })]
  const mocks = calcMocks(result({ segments }))
  await open(page, { ...mocks,
    '/jobs': (r: Route) => { calls.push('job'); return mocks['/jobs'](r) },
    '/zones': (r: Route) => {
      if (r.request().method() === 'POST') { calls.push('zone'); zones.push(r.request().postDataJSON()); return json(r, { status: 'created', id: 7 }, 201) }
      return json(r, { zones: zones.map((z, i) => ({ ...z, id: i + 7, created_at: '', active: 1 })), count: zones.length })
    } })
  await calculate(page)
  await expect(passage(page, /^Hors sentier \d/)).toBeVisible()
  await page.waitForTimeout(600)
  const at = await page.evaluate(async () => {
    const m = (window as unknown as { __map: { getSource(id: string): { getData(): Promise<{ features: { geometry: { coordinates: [number, number][] } }[] }> }; project(p: [number, number]): { x: number; y: number } } }).__map
    const line = (await m.getSource('route').getData()).features[1].geometry.coordinates
    return m.project(line[line.length >> 1])
  })
  await page.mouse.click(at.x, at.y)
  await expect(passage(page, /^Hors sentier \d/)).toHaveAttribute('aria-expanded', 'true')
  await expect(page.getByText("Pente jusqu'à 41°")).toBeVisible()
  await expect(page.getByText('Tracé : calculé sur le relief')).toBeVisible()

  await page.getByRole('button', { name: 'Éviter ce passage' }).click()
  expect(await shapes(page, 'avoided')).toHaveLength(1)
  await page.getByRole('button', { name: 'Recalculer' }).click()
  await expect.poll(() => calls).toEqual(['job', 'zone', 'job'])
  expect(zones[0]).toMatchObject({ name: 'Hors sentier, km 2,0', zone_type: 'forbidden', geojson: { type: 'Polygon' } })
  // la zone fait partie du nouveau calcul : rien n'est perime
  await expect(page.getByRole('button', { name: 'Exporter', exact: true })).toBeVisible()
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

// trois dangers que la fiche ne disait plus
const off = (from: number, to: number, deg: number, beyond: number) => part(from, to, { kind: 'offtrail', source: 'computed', grade: null, max_slope_deg: deg, beyond_profile_m: beyond })
for (const width of [1440, 390]) test(`alertes de pente visibles sans clic, ${width} px`, async ({ page }, info) => {
  await page.setViewportSize({ width, height: width > 400 ? 900 : 844 })
  const message = 'Hors sentier plus raide que ton profil sur 57 m, 42° au plus raide.'
  await open(page, calcMocks(result({
    segments: [part(0, 2, { grade: 'T3' }), off(2, 2.06, 42, 57), part(2.06, 3.72, { grade: 'T3' })], too_steep: { length_m: 57, longest_m: 19, max_deg: 42 },
    steep_passages: [{ from_km: 3, to_km: 3.012, length_m: 12, max_deg: 54, on_trail: true, very_steep: [] }],
    warnings: [{ code: 'beyond_profile', message }, { code: 'steep_passages', message: 'Pente de plus de 45°.' }],
  })))
  await calculate(page)
  const beyond = passage(page, 'Plus raide que ton niveau sur 57 m 42° au plus raide, km 2,0')
  await expect(beyond).toBeInViewport()
  await expect(alert(page, 'Pente de plus de 45° sur 12 m')).toBeInViewport()
  await page.screenshot({ path: info.outputPath('pente.png') })
  await beyond.click()
  await expect(page.getByRole('button', { name: 'Éviter ce passage' })).toBeVisible()
})

test('itineraire d\'avant les troncons : le glacier reste dit', async ({ page }, info) => {
  await open(page, history(detail({ segments: [], glacier_pct: 97.8, warnings: [] })))
  await openSaved(page)
  await expect(alert(page, 'Glacier sur 3,6 km')).toBeInViewport()
  await expect(page.getByRole('heading', { name: 'Parcours' })).toHaveCount(0)
  await page.screenshot({ path: info.outputPath('glacier.png') })
})
