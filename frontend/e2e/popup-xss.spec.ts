import { test, expect } from '@playwright/test'
import { calcMocks, calculate, open, openLayers, result, sheet, waitMapIdle } from './mocks'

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

const cases = [{
  name: 'traces',
  button: 'Traces de courses',
  path: '/library/geojson',
  layer: 'overlay-traces-line',
  data: line({ title: `${TRAP}Sommet`, notes: `${TRAP}note`, grade: 'PD', origin: 'recorded' }, 45.88),
}]

for (const c of cases) {
  test(`popup ${c.name} : nom piege affiche en texte`, async ({ page }) => {
    await page.addInitScript(() => { (window as unknown as { __xss: number }).__xss = 0 })
    await open(page, { ...calcMocks(result()), [c.path]: c.data })
    await calculate(page)
    await expect(sheet(page)).toBeVisible()
    await waitMapIdle(page)

    await openLayers(page)
    await page.getByLabel(c.button).check()
    await page.keyboard.press('Escape')
    await page.evaluate(() => (window as unknown as { __map: { jumpTo(o: object): void } }).__map.jumpTo({ center: [6.86, 45.9], zoom: 12 }))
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
    await expect(popup).toContainText('Relevée sur le terrain')
    await expect(popup.locator('img')).toHaveCount(0)
    expect(await page.evaluate(() => (window as unknown as { __xss: number }).__xss)).toBe(0)
  })
}
