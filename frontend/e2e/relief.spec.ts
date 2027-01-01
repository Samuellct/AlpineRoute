// relief du projet : a plat d'abord, puis en 3D sans rien demander ailleurs
import { test, expect } from '@playwright/test'
import type { Page } from '@playwright/test'
import { open } from './mocks'

interface TestMap {
  getPitch(): number
  getTerrain(): { source: string; exaggeration: number } | null
  queryTerrainElevation(p: [number, number]): number | null
  jumpTo(o: object): void
}
const ask = <T>(page: Page, f: (m: TestMap) => T) =>
  page.evaluate(`(${f.toString()})(window.__map)`) as Promise<T>

test('2D au premier chargement, 3D sur demande', async ({ page }) => {
  const asked: string[] = []
  page.on('request', r => { if (/relief\.pmtiles|terrain-rgb/.test(r.url())) asked.push(r.url()) })
  await open(page)
  const box = page.getByRole('button', { name: 'Relief 3D' })
  await expect(box).toHaveAttribute('aria-pressed', 'false')
  expect(await ask(page, m => [m.getPitch(), m.getTerrain()])).toEqual([0, null])

  await box.click()
  // premiere vue en 3D : plus de 10 s en webgl logiciel sur un runner
  await expect.poll(() => ask(page, m => m.queryTerrainElevation([6.87, 45.88])), { timeout: 60_000 }).toBeCloseTo(2000, 0)
  expect(await ask(page, m => m.getTerrain())).toMatchObject({ exaggeration: 1 })
  expect(asked.every(u => u.includes('/api/v1/map/relief.pmtiles'))).toBe(true)
  await expect(page.getByTestId('attribution')).toContainText('© Copernicus')

  // hors de l'emprise : dit a l'ecran
  const notice = page.getByText('Pas de relief 3D ici')
  await expect(notice).toHaveCount(0)
  await ask(page, m => m.jumpTo({ center: [2.35, 48.85] }))
  await expect(notice).toBeVisible()
  await box.click()
  await expect(notice).toHaveCount(0)
  await expect.poll(() => ask(page, m => m.getPitch())).toBe(0)
})

test('sans fichier de relief, le bouton est grise', async ({ page }) => {
  await open(page, { '/map': {} })
  await expect(page.getByRole('button', { name: 'Relief 3D' })).toBeDisabled()
})
