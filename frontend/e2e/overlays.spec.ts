import { test, expect } from '@playwright/test'
import type { Page, Route } from '@playwright/test'
import { mockNetwork, waitMapIdle, PNG } from './mocks'
import routeDetail from './fixtures/route.json' with { type: 'json' }

// les 6 calques : bouton -> layer maplibre attendu ; dev = calque rattache au job du calcul
const OVERLAYS = [
  { button: 'Pentes', layer: 'overlay-slopes-layer', dev: false },
  { button: 'Glaciers', layer: 'overlay-glaciers-fill', dev: false },
  { button: 'Coût', layer: 'overlay-cost-layer', dev: true },
  { button: 'Traces', layer: 'overlay-alpine-routes-line', dev: false },
  { button: 'Segments', layer: 'overlay-segments-line', dev: false },
  { button: 'Altitude', layer: 'overlay-altitude-layer', dev: true },
]

const summary: Record<string, unknown> = { ...routeDetail }
delete summary.geojson
delete summary.elevation_profile

// png + bornes en en-tetes, comme le backend
const surface = (r: Route) => r.fulfill({
  status: 200,
  contentType: 'image/png',
  headers: {
    'X-Bounds-South': '45.71', 'X-Bounds-North': '45.76',
    'X-Bounds-West': '6.98', 'X-Bounds-East': '7.03',
    'Access-Control-Expose-Headers': 'X-Bounds-South, X-Bounds-North, X-Bounds-West, X-Bounds-East',
  },
  body: PNG,
})

// calcul simule : job, sse termine d'un coup, calques du job
const JOB = 'a3f1c2d4e5b60718293a4b5c6d7e8f90'
const calcResult = {
  status: 'ok', route: routeDetail.geojson, computation_time_s: 1, strategy: 'raster',
  job_id: JOB, dev_layers: ['altitude', 'cost'],
}
const calcMocks = {
  '/calculate-async': { job_id: JOB },
  [`/progress/${JOB}`]: (r: Route) => r.fulfill({
    status: 200,
    contentType: 'text/event-stream',
    body: `data: ${JSON.stringify({ progress: 100, step: 'done', message: 'Terminé', status: 'completed', result: calcResult })}\n\n`,
  }),
  [`/jobs/${JOB}/layers/cost`]: surface,
  [`/jobs/${JOB}/layers/altitude`]: surface,
}

async function calculate(page: Page) {
  await page.addInitScript(() => localStorage.setItem(
    'alpineroute.hikerProfile', JSON.stringify({ max_grade: 4, glacier: false, climbing: false })))
  await page.goto('/')
  await waitMapIdle(page)
  const box = (await page.locator('canvas.maplibregl-canvas').boundingBox())!
  await page.mouse.click(box.x + box.width * 0.45, box.y + box.height * 0.5)
  await page.mouse.click(box.x + box.width * 0.55, box.y + box.height * 0.4)
  await page.getByRole('button', { name: 'Calculer' }).click()
}

const hasLayer = (page: Page, id: string) => page.evaluate(id => {
  const m = (window as unknown as { __map?: { getLayer(id: string): unknown } }).__map
  return !!m && !!m.getLayer(id)
}, id)

// lance un zoom et dit si la carte est occupee juste apres (style pas "loaded")
const zoomBy = (page: Page, dz: number) => page.evaluate(async dz => {
  const m = (window as unknown as { __map: { getZoom(): number, zoomTo(z: number, o: object): void, isStyleLoaded(): boolean } }).__map
  m.zoomTo(m.getZoom() + dz, { duration: 400 })
  // deux frames : les nouvelles tuiles sont demandees
  await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))
  return !m.isStyleLoaded()
}, dz)

for (const o of OVERLAYS) {
  test(`calque ${o.button} : 20 bascules pendant chargement et zoom`, async ({ page }) => {
    await mockNetwork(page, {
      '/routes': { routes: [summary], total: 1 },
      '/routes/1': routeDetail,
      ...calcMocks,
    })
    if (o.dev) {
      // cout et altitude : calques du calcul, il faut un calcul
      await calculate(page)
    } else {
      await page.goto('/')
      // itineraire charge pendant que la carte demarre
      await page.getByRole('button', { name: 'Historique' }).click()
      await page.getByText('Route #1').click()
    }

    // dispatchEvent : le panneau du profil peut recouvrir les boutons du bas
    const btn = page.getByRole('button', { name: o.button, exact: true })
    for (let i = 0; i < 19; i++) {
      await btn.dispatchEvent('click')
      await page.waitForTimeout(40 + (i % 4) * 30)
      if (i === 10) await zoomBy(page, 1)
    }

    // 20e bascule (eteint) pendant un zoom, carte occupee a charger ses tuiles
    await waitMapIdle(page)
    expect(await zoomBy(page, -1)).toBe(true)
    await btn.dispatchEvent('click')
    await waitMapIdle(page)
    expect(await hasLayer(page, o.layer)).toBe(false)

    // 21e (allume) pareil : le calque doit revenir
    expect(await zoomBy(page, 1)).toBe(true)
    await btn.dispatchEvent('click')
    await waitMapIdle(page)
    await expect.poll(() => hasLayer(page, o.layer), { timeout: 10_000 }).toBe(true)
  })
}

test('itineraire enregistre : pas de boutons Coût ni Altitude', async ({ page }) => {
  await mockNetwork(page, { '/routes': { routes: [summary], total: 1 }, '/routes/1': routeDetail })
  await page.goto('/')
  await page.getByRole('button', { name: 'Historique' }).click()
  await page.getByText('Route #1').click()
  await expect(page.getByRole('button', { name: 'Glaciers', exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Coût', exact: true })).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Altitude', exact: true })).toHaveCount(0)
})
