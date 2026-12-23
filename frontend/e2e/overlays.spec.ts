import { test, expect } from '@playwright/test'
import type { Page, Route } from '@playwright/test'
import { mockNetwork, waitMapIdle, PNG } from './mocks'
import routeDetail from './fixtures/route.json' with { type: 'json' }

// les 6 calques : bouton -> layer maplibre attendu
const OVERLAYS = [
  { button: 'Pentes', layer: 'overlay-slopes-layer' },
  { button: 'Glaciers', layer: 'overlay-glaciers-fill' },
  { button: 'Coût', layer: 'overlay-cost-layer' },
  { button: 'Traces', layer: 'overlay-alpine-routes-line' },
  { button: 'Segments', layer: 'overlay-segments-line' },
  { button: 'Altitude', layer: 'overlay-altitude-layer' },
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
      '/cost-surface': surface,
      '/altitude-surface': surface,
    })
    await page.goto('/')

    // itinere charge pendant que la carte demarre (cout et altitude en ont besoin)
    await page.getByRole('button', { name: 'Historique' }).click()
    await page.getByText('Route #1').click()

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
