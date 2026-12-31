import { test, expect } from '@playwright/test'
import type { Page, Route } from '@playwright/test'
import { PNG, calcMocks, calculate, history, mockNetwork, open, result, waitMapIdle } from './mocks'

// petite carte : le webgl logiciel de la CI suit mieux
test.use({ viewport: { width: 900, height: 600 } })

// les 6 calques : bouton -> layer maplibre attendu ; dev = calque rattache au job du calcul
const OVERLAYS = [
  { button: 'Pentes', layer: 'overlay-slopes-layer', dev: false },
  { button: 'Glaciers', layer: 'overlay-glaciers-fill', dev: false },
  { button: 'Coût', layer: 'overlay-cost-layer', dev: true },
  { button: 'Traces', layer: 'overlay-alpine-routes-line', dev: false },
  { button: 'Segments', layer: 'overlay-segments-line', dev: false },
  { button: 'Altitude', layer: 'overlay-altitude-layer', dev: true },
]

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

// calcul simule, avec les calques du job
const devMocks = {
  ...calcMocks(result({}, { job_id: 'a', dev_layers: ['altitude', 'cost'] })),
  '/jobs/a/layers/cost': surface, '/jobs/a/layers/altitude': surface,
}

const hasLayer = (page: Page, id: string) => page.evaluate(id => {
  const m = (window as unknown as { __map?: { getLayer(id: string): unknown } }).__map
  return !!m && !!m.getLayer(id)
}, id)

// lance un zoom et dit si la carte est occupee juste apres (style pas "loaded")
const zoomBy = (page: Page, dz: number) => page.evaluate(async dz => {
  const m = (window as unknown as { __map: { getZoom(): number, zoomTo(z: number, o: object): void, isStyleLoaded(): boolean } }).__map
  m.zoomTo(m.getZoom() + dz, { duration: 400 })
  // les nouvelles tuiles ne sont demandees qu'au passage d'un zoom entier
  for (let i = 0; i < 40 && m.isStyleLoaded(); i++) await new Promise(r => requestAnimationFrame(r))
  return !m.isStyleLoaded()
}, dz)

for (const o of OVERLAYS) {
  test(`calque ${o.button} : 20 bascules pendant chargement et zoom`, async ({ page }) => {
    if (o.dev) {
      // cout et altitude : calques du calcul, il faut un calcul
      await open(page, devMocks)
      await calculate(page)
      await expect(page.getByText('Résultats')).toBeVisible()
    } else {
      await mockNetwork(page, history())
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
  await mockNetwork(page, history())
  await page.goto('/')
  await page.getByRole('button', { name: 'Historique' }).click()
  await page.getByText('Route #1').click()
  await expect(page.getByRole('button', { name: 'Glaciers', exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Coût', exact: true })).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Altitude', exact: true })).toHaveCount(0)
})
