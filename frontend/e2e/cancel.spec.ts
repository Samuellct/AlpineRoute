// annuler : le serveur est prevenu, l'ecran revient au repos
import { test, expect } from '@playwright/test'
import type { Route } from '@playwright/test'
import { calculate, distance, done, json, open, result, sse } from './mocks'

for (const width of [1280, 390]) {
  test(`annuler un calcul, ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 800 })
    const calls: string[] = []
    await open(page, {
      '/jobs': { job_id: 'a' },
      '/jobs/a': (r: Route) => { calls.push(r.request().method()); return json(r, { status: 'cancelled', progress: 0, step: 'init', message: '', seq: 3 }) },
      '/jobs/a/events': async (r: Route) => {
        await new Promise(res => setTimeout(res, 2500))
        await sse(r, done(result())).catch(() => {})
      },
    })
    await calculate(page)
    await page.waitForTimeout(300)
    await page.screenshot({ path: `test-results/cancel-${width}.png` })
    await page.getByRole('button', { name: 'Annuler' }).click()
    await expect(page.getByRole('button', { name: 'Calculer' })).toBeEnabled()
    await expect.poll(() => calls).toEqual(['DELETE'])
    await page.waitForTimeout(2600)
    await expect(distance(page)).toHaveCount(0)
  })
}
