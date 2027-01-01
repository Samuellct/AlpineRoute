// fond OSM prepare par le projet : par defaut, sans reseau exterieur, en 2D comme en relief
import { test, expect } from '@playwright/test'
import type { Page } from '@playwright/test'
import { open, openLayers, waitMapIdle } from './mocks'

interface TestMap {
  getStyle(): { layers: { id: string }[] }
  jumpTo(o: object): void
  queryRenderedFeatures(o: { layers: string[] }): { properties: { sac?: number } }[]
}
const ask = <T>(page: Page, f: (m: TestMap) => T) => page.evaluate(`(${f.toString()})(window.__map)`) as Promise<T>
const drawn = (page: Page) => ask(page, m => m.getStyle().layers.map(l => l.id).filter(id => /^(osm-road|basemap-ign)$/.test(id)))
const outside = (page: Page) => {
  const asked: string[] = []
  page.on('request', r => { if (new URL(r.url()).hostname !== 'localhost' && !r.url().startsWith('blob:') && !r.url().startsWith('data:')) asked.push(r.url()) })
  return asked
}

test('fond OSM par defaut : sentiers cotes, rien demande ailleurs', async ({ page }) => {
  const asked = outside(page)
  const wrong: string[] = []     // style refuse, police ou symbole absent
  // les runners rendent sans carte graphique : le pilote s'y plaint de sa lenteur
  page.on('console', m => { if (m.type() !== 'log' && !m.text().includes('GL Driver Message')) wrong.push(m.text()) })
  await open(page)
  await expect.poll(() => drawn(page)).toEqual(['osm-road'])
  await ask(page, m => m.jumpTo({ center: [6.8705, 45.881], zoom: 14.5 }))
  await waitMapIdle(page)
  const trails = () => ask(page, m => m.queryRenderedFeatures({ layers: [0, 1, 2, 3, 4, 5, 6].map(n => `osm-trail-${n}`) }).length)
  await expect.poll(trails).toBeGreaterThan(0)
  for (const width of [1280, 390]) {
    await page.setViewportSize({ width, height: 844 })
    await openLayers(page)
    await expect(page.getByText('Sans cotation')).toBeVisible()
    await page.getByLabel('Difficulté des sentiers').uncheck()
    await expect(page.getByText('Sans cotation')).toHaveCount(0)
    await page.getByLabel('Difficulté des sentiers').check()
    await page.keyboard.press('Escape')
  }
  await page.getByRole('button', { name: 'Relief 3D' }).click()
  await waitMapIdle(page)
  expect(wrong).toEqual([])
  expect(asked).toEqual([])
})

test('changer de fond, puis sortir de l\'emprise', async ({ page }) => {
  await open(page)
  await openLayers(page)
  const notice = page.getByText('Hors du fond OpenStreetMap : Plan IGN')
  await page.getByRole('radio', { name: 'Photos' }).click()
  await expect.poll(() => drawn(page)).toEqual(['basemap-ign'])
  await page.getByRole('radio', { name: 'OSM' }).click()
  await expect.poll(() => drawn(page)).toEqual(['osm-road'])
  await expect(notice).toHaveCount(0)
  await ask(page, m => m.jumpTo({ center: [2.35, 48.85] }))
  await expect(notice).toBeVisible()
  await expect.poll(() => drawn(page)).toEqual(['basemap-ign'])
  await ask(page, m => m.jumpTo({ center: [6.87, 45.88] }))
  await expect(notice).toHaveCount(0)
  await expect.poll(() => drawn(page)).toEqual(['osm-road'])
})

test('un calque reste au-dessus du fond quand il change', async ({ page }) => {
  await open(page)
  await openLayers(page)
  await page.getByLabel('Glaciers', { exact: true }).check()
  await page.getByRole('radio', { name: 'IGN' }).click()
  await page.getByRole('radio', { name: 'OSM' }).click()
  await expect.poll(() => drawn(page)).toEqual(['osm-road'])
  const order = await ask(page, m => m.getStyle().layers.map(l => l.id))
  expect(order.indexOf('overlay-glaciers-fill')).toBeGreaterThan(order.indexOf('osm-city'))
  expect(order.indexOf('route-line')).toBeGreaterThan(order.indexOf('overlay-glaciers-fill'))
})

test('serveur sans fond : Plan IGN', async ({ page }) => {
  await open(page, { '/map': {} })
  await expect.poll(() => drawn(page)).toEqual(['basemap-ign'])
})
