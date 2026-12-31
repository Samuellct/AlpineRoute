// parcours de bout en bout : suppression, telephone, build, reponse inattendue
import { test, expect } from '@playwright/test'
import type { Route } from '@playwright/test'
import { calcMocks, calculate, detail, distance, gpxFile, history, json, mockNetwork, open, place, result } from './mocks'

const ZONE = { id: 4, created_at: '', name: 'Séracs du Géant', zone_type: 'serac', cost_multiplier: 50, active: 1,
  geojson: { type: 'Polygon', coordinates: [[[6.86, 45.87], [6.88, 45.87], [6.88, 45.89], [6.86, 45.87]]] } }

test('supprimer un itineraire et une zone', async ({ page }) => {
  const calls: string[] = []
  const gone = (r: Route, id: number) => { calls.push(`${r.request().method()} ${id}`); return json(r, { status: 'deleted', id }) }
  let kept = [detail()]
  await open(page, {
    ...history(),
    '/routes': (r: Route) => json(r, { routes: kept.map(d => ({ ...d, geojson: undefined, warnings: undefined })), count: kept.length }),
    '/routes/1': (r: Route) => { kept = []; return gone(r, 1) },
    '/zones': { zones: [ZONE], count: 1 }, '/zones/4': (r: Route) => gone(r, 4),
  })
  await page.getByRole('button', { name: 'Supprimer Séracs du Géant' }).click()
  await expect(page.getByText('Aucune zone')).toBeVisible()
  await page.getByRole('button', { name: 'Historique' }).click()
  await page.getByRole('button', { name: 'Supprimer Route #1' }).click()
  await expect(page.getByText('Aucune route sauvegardée')).toBeVisible()
  await expect.poll(() => calls).toEqual(['DELETE 4', 'DELETE 1'])
})

test('au telephone : calcul, lecture, export', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  const sent: unknown[] = []
  await open(page, { ...calcMocks(result()), '/export/gpx': gpxFile(sent) })
  await calculate(page)
  await expect(distance(page)).toContainText('3.72 km')
  const file = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Export GPX' }).click()
  expect((await file).suggestedFilename()).toMatch(/\.gpx$/)
  await page.getByRole('button', { name: 'Masquer le panneau' }).click()
  await page.getByRole('button', { name: 'Afficher le panneau' }).click()
  await expect(distance(page)).toBeVisible()
  await page.screenshot({ path: 'test-results/phone.png' })
})

test('le build calcule et exporte sous la csp de nginx', async ({ page }) => {
  const refused: string[] = []
  page.on('console', m => { if (/Content Security Policy/i.test(m.text())) refused.push(m.text()) })
  page.on('pageerror', e => refused.push(e.message))
  await page.addInitScript(() => localStorage.setItem('alpineroute.hikerProfile', JSON.stringify({ max_grade: 4 })))
  await mockNetwork(page, { ...calcMocks(result()), '/export/gpx': gpxFile([]) })
  await page.goto('http://localhost:5181/')
  await expect(page.locator('canvas.maplibregl-canvas')).toBeVisible()
  await place(page)
  await page.getByRole('button', { name: 'Calculer' }).click()
  await expect(distance(page)).toContainText('3.72 km')
  await expect(page.locator('.recharts-surface').first()).toBeVisible()
  const file = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Export GPX' }).click()
  await file
  expect(refused).toEqual([])
})

test('une reponse hors contrat ne vide pas l\'ecran', async ({ page }) => {
  await open(page, { ...history(), '/routes/1': { ...detail(), geojson: { type: 'Feature' } }, '/zones': '<html>' })
  await expect(page.getByRole('alert')).toHaveText('Réponse du serveur illisible. Réessayer plus tard.')
  await page.getByRole('button', { name: 'Historique' }).click()
  await page.getByText('Route #1').click()
  await expect(page.getByRole('alert')).toHaveText('Réponse du serveur illisible. Réessayer plus tard.')
  await expect(page.getByRole('button', { name: 'Calcul', exact: true })).toBeVisible()
})
