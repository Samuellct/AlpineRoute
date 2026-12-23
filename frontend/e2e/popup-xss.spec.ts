import { test, expect } from '@playwright/test'
import { mockNetwork, waitMapIdle } from './mocks'

const TRAP = '<img src=x onerror="window.__xss=1">'

// une ligne est-ouest qui passe par le centre de la carte
const line = (props: Record<string, unknown>, lat: number) => ({
  type: 'FeatureCollection',
  features: [{
    type: 'Feature',
    properties: props,
    geometry: { type: 'LineString', coordinates: [[6.85, lat], [6.89, lat]] },
  }],
})

const cases = [
  {
    name: 'traces',
    button: 'Traces',
    path: '/alpine-routes/geojson',
    layer: 'overlay-alpine-routes-line',
    data: line({ summit: `${TRAP}Sommet`, voie: `${TRAP}voie`, grade: 'PD' }, 45.88),
  },
  {
    name: 'segments',
    button: 'Segments',
    path: '/terrain-segments/geojson',
    layer: 'overlay-segments-line',
    data: line({ start_name: `${TRAP}A`, end_name: 'B', notes: `${TRAP}note` }, 45.88),
  },
]

for (const c of cases) {
  test(`popup ${c.name} : nom piege affiche en texte`, async ({ page }) => {
    await page.addInitScript(() => { (window as unknown as { __xss: number }).__xss = 0 })
    await mockNetwork(page, { [c.path]: c.data })
    await page.goto('/')
    await waitMapIdle(page)

    // vue a plat, sinon le pitch decale la projection
    await page.getByLabel('Relief 3D').uncheck()
    await waitMapIdle(page)

    await page.getByRole('button', { name: c.button, exact: true }).click()
    await expect.poll(() => page.evaluate(id => {
      const m = (window as unknown as { __map: { getLayer(id: string): unknown } }).__map
      return !!m.getLayer(id)
    }, c.layer)).toBe(true)
    await waitMapIdle(page)

    const box = await page.locator('.maplibregl-canvas').boundingBox()
    const pt = await page.evaluate(() => {
      const m = (window as unknown as { __map: { project(ll: [number, number]): { x: number, y: number } } }).__map
      return m.project([6.87, 45.88])
    })
    await page.mouse.move(box!.x + pt.x, box!.y + pt.y)

    const popup = page.locator('.maplibregl-popup-content')
    await expect(popup).toContainText(TRAP)
    await expect(popup.locator('img')).toHaveCount(0)
    expect(await page.evaluate(() => (window as unknown as { __xss: number }).__xss)).toBe(0)
  })
}
