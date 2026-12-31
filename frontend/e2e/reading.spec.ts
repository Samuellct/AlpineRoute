// lecture du resultat : danger, credits, controles jamais recouverts
import { test, expect } from '@playwright/test'
import type { Page } from '@playwright/test'
import { calcMocks, calculate, open, result } from './mocks'

const GLACIER = { code: 'glacier', message: 'Glacier sur 3,4 km, contours de 2024. Crevasses non connues.' }
const STEEP = [
  { from_km: 1, to_km: 1.1, length_m: 100, max_deg: 61, on_trail: false, very_steep: [[1.04, 1.06]], heights_m: [38] },
  { from_km: 2, to_km: 2.02, length_m: 20, max_deg: 47, on_trail: true, very_steep: [] },
]
const rich = result({
  steep_passages: STEEP, out_of_profile: [{ reason: 'slope', km: 0.04 }, { reason: 'glacier', km: 3.4 }], warnings: [GLACIER],
  duration: { activity: 'alpinism' as const, moving_h: 1.1, p25_h: 1.6, p50_h: 2, p75_h: 2.42, p90_h: 3.85 },
  daylight: { month: 7, sunrise_h: 6, sunset_h: 21 },
}, { job_id: 'a', dev_layers: ['altitude', 'cost'], warnings: [GLACIER] })

const paint = (page: Page, prop: string) => page.evaluate(p =>
  (window as unknown as { __map: { getPaintProperty(l: string, p: string): unknown } }).__map.getPaintProperty('route-line', p), prop)

test('passages, motifs, glacier et heure', async ({ page }) => {
  await open(page, calcMocks(rich))
  await calculate(page)
  const row = page.getByRole('listitem').filter({ hasText: 'km 1,0' })
  await expect(row).toContainText('100 m')
  await expect(row).toContainText('61°')
  await expect(row).toContainText('38 m de haut')
  await expect(page.getByRole('listitem').filter({ hasText: 'pente trop raide' })).toContainText('40 m')
  await expect(page.getByRole('listitem').filter({ hasText: 'glacier' })).toContainText('3,4 km')
  await expect(page.getByText(GLACIER.message)).toBeVisible()
  await expect(page.getByText('Avant la nuit')).toBeVisible()
  await expect(page.getByText('au plus tard')).toHaveCount(0)
})

test('itineraire tout en sentiers : pas de valeur absente a l\'ecran', async ({ page }) => {
  await open(page, calcMocks(result({ resolution_m: undefined, glacier_pct: undefined }, { strategy: 'network' })))
  await calculate(page)
  await expect(page.getByText('Résultats')).toBeVisible()
  await expect(page.getByText('Résolution')).toHaveCount(0)
  expect(await page.locator('body').innerText()).not.toMatch(/undefined|null|NaN/)
})

test('trace bleu, altitude sur demande, legende des pentes', async ({ page }) => {
  await open(page, calcMocks(result()))
  await calculate(page)
  await expect(page.getByText('Résultats')).toBeVisible()
  expect(await paint(page, 'line-color')).toBe('#1d4ed8')
  expect(await paint(page, 'line-gradient')).toBeUndefined()
  await page.getByRole('button', { name: 'Altitude du tracé' }).click()
  await expect.poll(() => paint(page, 'line-gradient')).toBeTruthy()
  await page.getByRole('button', { name: 'Altitude du tracé' }).click()
  await expect.poll(() => paint(page, 'line-gradient')).toBeUndefined()
  await page.getByRole('button', { name: 'Pentes', exact: true }).click()
  for (const label of ['30 à 35°', '35 à 40°', '40 à 45°', 'Plus de 45°']) await expect(page.getByText(label)).toBeVisible()
})

test('les credits suivent le fond, Echap ferme les sources', async ({ page }) => {
  await open(page, calcMocks(result()))
  const credits = page.getByTestId('attribution')
  await page.getByLabel('Relief 3D').uncheck()
  await expect(credits).toHaveText('© IGNSources')
  await page.getByRole('button', { name: 'Topo', exact: true }).click()
  await expect(credits).toHaveText('© MapTiler© OpenStreetMapSources')
  await page.getByRole('button', { name: 'Plan IGN' }).click()
  await calculate(page)
  await expect(credits).toHaveText('© IGN© OpenStreetMapSources')
  await credits.getByRole('button', { name: 'Sources' }).click()
  const dialog = page.getByRole('dialog', { name: 'Sources' })
  for (const s of ['OpenStreetMap', 'IGN', 'ESA WorldCover', 'Copernicus GLO-30', 'RGI 7.0', 'Nominatim']) {
    await expect(dialog.getByRole('link', { name: s })).toBeVisible()
  }
  await page.keyboard.press('Escape')
  await expect(dialog).toHaveCount(0)
})

test('sans cle maptiler : fonds IGN seuls, relief signale', async ({ page }) => {
  const asked: string[] = []
  page.on('request', r => { if (r.url().includes('maptiler')) asked.push(r.url()) })
  await open(page, {}, { url: 'http://localhost:5180/' })
  await expect(page.getByLabel('Relief 3D indisponible')).toBeDisabled()
  await expect(page.getByRole('button', { name: 'Topo', exact: true })).toHaveCount(0)
  await expect(page.getByTestId('attribution')).toHaveText('© IGNSources')
  expect(asked.filter(u => u.includes('api.maptiler.com'))).toEqual([])
})

test('survoler le profil montre le point sur la carte', async ({ page }) => {
  await open(page, calcMocks(result()))
  await calculate(page)
  const box = (await page.locator('.recharts-surface').first().boundingBox())!
  await expect(page.locator('.maplibregl-marker')).toHaveCount(2)
  await page.mouse.move(box.x + box.width * 0.4, box.y + box.height / 2)
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height / 2)
  await expect(page.locator('.maplibregl-marker')).toHaveCount(3)
  await page.mouse.move(box.x + box.width * 0.5, box.y - 200)
  await expect(page.locator('.maplibregl-marker')).toHaveCount(2)
})

test('la bascule 3D garde la vue', async ({ page }) => {
  await open(page, calcMocks(result()))
  await calculate(page)
  await expect(page.getByText('Résultats')).toBeVisible()
  await page.waitForTimeout(1500)
  const view = () => page.evaluate(() => {
    const m = (window as unknown as { __map: { getZoom(): number, getCenter(): { lng: number, lat: number } } }).__map
    return [m.getZoom(), m.getCenter().lng, m.getCenter().lat].map(v => +v.toFixed(3))
  })
  await page.evaluate(() => (window as unknown as { __map: { jumpTo(o: object): void } }).__map.jumpTo({ zoom: 15.5, center: [6.9, 45.9] }))
  await page.getByLabel('Relief 3D').click()
  await page.waitForTimeout(1200)
  expect(await view()).toEqual([15.5, 6.9, 45.9])
})

for (const [width, height] of [[1920, 1080], [1280, 778], [390, 844]]) {
  test(`profil ouvert, tout reste cliquable en ${width} x ${height}`, async ({ page }) => {
    await page.setViewportSize({ width, height })
    await open(page, calcMocks(rich))
    await calculate(page)
    await expect(page.getByRole('button', { name: 'Masquer le profil' })).toBeVisible()
    // trial : echoue si un autre element recoit le clic
    const free = (name: string) => page.getByRole('button', { name, exact: true }).click({ trial: true, timeout: 5000 })
    for (const name of ['Export GPX', 'Export GeoJSON', 'Dessiner zone', 'Réinitialiser', 'Masquer le panneau']) await free(name)
    await page.getByText(GLACIER.message).click({ trial: true })
    await page.getByText('Résultats').click({ trial: true })

    // au telephone le panneau couvre la carte : on le ferme pour s'en servir
    if (width < 640) await page.getByRole('button', { name: 'Masquer le panneau' }).click()
    for (const name of ['Altitude du tracé', 'Pentes', 'Glaciers', 'Coût', 'Traces', 'Segments', 'Altitude',
      'Plan IGN', 'Photos IGN', 'Topo', 'Satellite', 'Sources', 'Zoom in', 'Masquer le profil altimétrique']) await free(name)
  })
}
