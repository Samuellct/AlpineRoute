// lecture du resultat : danger, credits, controles jamais recouverts
import tokens from '../src/design/tokens.json' with { type: 'json' }
import { test, expect } from '@playwright/test'
import type { Page } from '@playwright/test'
import { alert, calcMocks, calculate, distance, open, openLayers, openSettings, part, passage, result, sheet } from './mocks'

const GLACIER = { code: 'glacier', message: 'Glacier sur 3,4 km, contours de 2024. Crevasses non connues.' }
const STEEP = [
  { from_km: 1, to_km: 1.1, length_m: 100, max_deg: 61, on_trail: false, very_steep: [[1.04, 1.06]], heights_m: [38] },
  { from_km: 2, to_km: 2.02, length_m: 20, max_deg: 47, on_trail: true, very_steep: [] },
]
const SEGMENTS = [
  part(0, 1.5), part(1.5, 3, { kind: 'offtrail', source: 'computed', grade: null, glacier: true, glacier_years: [2024, 2024], max_slope_deg: 41 }),
  part(3, 3.72, { grade: 'T4', observed: '2026-12-23' }),
]
const rich = result({
  steep_passages: STEEP, segments: SEGMENTS, out_of_profile: [{ reason: 'slope', km: 0.04 }, { reason: 'glacier', km: 3.4 }], warnings: [GLACIER],
  glacier_years: [2024, 2024],
  duration: { activity: 'alpinism' as const, moving_h: 1.1, p25_h: 1.6, p50_h: 2, p75_h: 2.42, p90_h: 3.85 },
  daylight: { month: 7, sunrise_h: 6, sunset_h: 21 },
}, { job_id: 'a', dev_layers: ['altitude', 'cost'], warnings: [GLACIER] })

const paint = (page: Page, prop: string) => page.evaluate(p =>
  (window as unknown as { __map: { getPaintProperty(l: string, p: string): unknown } }).__map.getPaintProperty('route-line', p), prop)

for (const width of [1280, 390]) {
  test(`chiffres, passage cle, alertes puis passages, ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 })
    await open(page, calcMocks(rich))
    await calculate(page)
    await expect(distance(page)).toContainText('3,7 km')
    await expect(sheet(page).locator('.figures')).toContainText('1 h 35 à 2 h 30')
    // le plus dur en premier, puis la gravite
    const lines = page.getByRole('list', { name: 'Alertes' }).locator('> li')
    await expect(lines.nth(0)).toContainText('Passage clé')
    await expect(lines.nth(0)).toContainText('km 1,0 sur OpenStreetMap')
    await expect(lines.nth(1)).toContainText('Hors de ton profil : pente, glacier')
    await expect(lines.nth(2)).toContainText('Passage raide')
    await expect(lines.nth(3)).toContainText('Glacier sur 1,5 km')
    await expect(lines.last()).toContainText('Dangers non évalués')
    await alert(page, 'Hors de ton profil').getByRole('button').click()
    await expect(alert(page, 'Hors de ton profil')).toContainText('pente, 40 m')
    await alert(page, 'Glacier sur').getByRole('button').click()
    await expect(alert(page, 'Glacier sur')).toContainText('Contours du glacier : 2024')

    await lines.nth(0).getByRole('button').click()
    await expect(passage(page, 'Passage clé')).toHaveAttribute('aria-expanded', 'true')
    await expect(page.getByText("Pente jusqu'à 61°")).toBeVisible()
    await passage(page, 'Sentier T4').click()
    await expect(page.getByText('Tracé : OpenStreetMap, 23/12/2026')).toBeVisible()
    await expect(page.getByRole('link', { name: '112' })).toBeVisible()
    await expect(page.getByRole('link', { name: 'Conditions du massif' })).toHaveAttribute('href', /chamoniarde/)
    await expect(page.getByText(/confiance/i)).toHaveCount(0)
  })
}

test('itineraire tout en sentiers : pas de valeur absente a l\'ecran', async ({ page }) => {
  await open(page, calcMocks(result({ resolution_m: undefined, glacier_pct: undefined }, { strategy: 'network' })))
  await calculate(page)
  await expect(sheet(page)).toBeVisible()
  await page.getByText('Détails du calcul').click()
  await expect(sheet(page).getByText('Relief', { exact: true })).toHaveCount(0)
  expect(await page.locator('body').innerText()).not.toMatch(/undefined|null|NaN/)
})

test('trace bleu, legende des pentes', async ({ page }) => {
  await open(page, calcMocks(result()))
  await calculate(page)
  await expect(sheet(page)).toBeVisible()
  expect(await paint(page, 'line-color')).toBe(tokens.route.line)
  await openLayers(page)
  await page.getByLabel('Pentes').check()
  for (const label of ['30 à 35°', '35 à 40°', '40 à 45°', 'Plus de 45°']) await expect(page.getByText(label, { exact: true })).toBeVisible()
})

test('les credits suivent le fond, Echap ferme les sources', async ({ page }) => {
  await open(page, calcMocks(result()))
  const credits = page.getByTestId('attribution')
  await expect(credits).toHaveText('© OpenStreetMap© IGN© CopernicusSources')
  await openLayers(page)
  await page.getByRole('radio', { name: 'IGN' }).click()
  await page.keyboard.press('Escape')
  await expect(credits).toHaveText('© IGNSources')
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
  await expect(sheet(page)).toBeVisible()
  await page.waitForTimeout(1500)
  const view = () => page.evaluate(() => {
    const m = (window as unknown as { __map: { getZoom(): number, getCenter(): { lng: number, lat: number } } }).__map
    return [m.getZoom(), m.getCenter().lng, m.getCenter().lat].map(v => +v.toFixed(3))
  })
  await page.evaluate(() => (window as unknown as { __map: { jumpTo(o: object): void } }).__map.jumpTo({ zoom: 15.5, center: [6.9, 45.9] }))
  await page.getByRole('button', { name: 'Relief 3D' }).click()
  await page.waitForTimeout(1200)
  expect(await view()).toEqual([15.5, 6.9, 45.9])
})

for (const [width, height] of [[1920, 1080], [1280, 778], [390, 844]]) {
  test(`aucun controle recouvert en ${width} x ${height}`, async ({ page }) => {
    await page.setViewportSize({ width, height })
    await open(page, calcMocks(rich))
    // trial : echoue si un autre element recoit le clic
    const free = (name: string) => page.getByRole('button', { name, exact: true }).click({ trial: true, timeout: 5000 })
    const zoom = width > 760 ? ['Zoom avant', 'Zoom arrière'] : []
    for (const name of ['Réglages', 'Historique', 'Inverser départ et arrivée', 'Calques', 'Relief 3D', 'Sources', ...zoom]) await free(name)
    await calculate(page)
    for (const name of ['Exporter', 'Profil', 'Modifier le trajet', 'Réglages', 'Calques', 'Relief 3D', 'Sources', ...zoom]) await free(name)
    await page.getByText('Détails du calcul').click()
    await free('Export GeoJSON')
    await openSettings(page)
    for (const name of ['Fermer', 'Plus de réglages', 'Dessiner une zone']) await page.getByRole('complementary').getByRole('button', { name }).click({ trial: true })
    await page.keyboard.press('Escape')
    await openLayers(page)
    for (const name of ['Pentes', 'Glaciers', 'Coût du passage', 'Altitude']) await page.getByLabel(name, { exact: true }).click({ trial: true })
    await page.keyboard.press('Escape')
    // profil masque : la carte reprend sa place
    await page.getByRole('button', { name: 'Profil', exact: true }).click()
    await expect(page.locator('.recharts-surface')).toBeHidden()
  })
}
