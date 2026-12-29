import { test, expect } from '@playwright/test'
import type { Page, Route } from '@playwright/test'
import { chooseAlpinism, mockNetwork, waitMapIdle } from './mocks'
import routeDetail from './fixtures/route.json' with { type: 'json' }

const JOB = 'b3f1c2d4e5b60718293a4b5c6d7e8f91'
const PASSAGES = [
  { from_km: 1, to_km: 1.1, length_m: 100, max_deg: 61, on_trail: false, very_steep: [[1.04, 1.06]] },
  { from_km: 2, to_km: 2.02, length_m: 20, max_deg: 47, on_trail: true, very_steep: [] },
]
const route = {
  ...routeDetail.geojson,
  properties: { ...routeDetail.geojson.properties, distance_km: 3.72, steep_passages: PASSAGES },
}

async function calculate(page: Page, bodies: unknown[], shown: object = route) {
  await mockNetwork(page, {
    '/calculate-async': (r: Route) => {
      bodies.push(r.request().postDataJSON())
      return r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ job_id: JOB }) })
    },
    [`/progress/${JOB}`]: (r: Route) => r.fulfill({
      status: 200,
      contentType: 'text/event-stream',
      body: `data: ${JSON.stringify({ progress: 100, step: 'done', message: '', status: 'completed',
        result: { status: 'ok', route: shown, computation_time_s: 1, strategy: 'raster', job_id: JOB } })}\n\n`,
    }),
  })
  await page.goto('/')
  await waitMapIdle(page)
  const box = (await page.locator('canvas.maplibregl-canvas').boundingBox())!
  await page.mouse.click(box.x + box.width * 0.45, box.y + box.height * 0.5)
  await page.mouse.click(box.x + box.width * 0.55, box.y + box.height * 0.4)
}

test('alpinisme : profil envoye, passages raides colores', async ({ page }) => {
  const bodies: { profile: Record<string, unknown> }[] = []
  await calculate(page, bodies)
  await page.getByRole('radio', { name: 'Alpinisme' }).click()
  await chooseAlpinism(page)
  await page.getByRole('button', { name: 'Calculer' }).click()
  await expect(page.getByText('Passages raides')).toHaveCount(2) // liste et legende
  expect(bodies[0].profile).toMatchObject({ activity: 'alpinism', max_grade: 6, glacier: true, climbing: true })

  const drawn = await page.evaluate(() => {
    const m = (window as unknown as { __map: { getSource(id: string): { getData(): Promise<{ features: { properties: { color: string } }[] }> } } }).__map
    return m.getSource('steep').getData()
  })
  expect(drawn.features.map(f => f.properties.color)).toEqual(['#f97316', '#f97316', '#dc2626'])
})

test('partie dessinee en pointille, avec sa legende', async ({ page }) => {
  const drawn = { ...route, properties: { ...route.properties, steep_passages: [], drawn_km: 1.5, drawn_spans: [[1, 2.5]] } }
  await calculate(page, [], drawn)
  await page.getByRole('radio', { name: 'Alpinisme' }).click()
  await chooseAlpinism(page)
  await page.getByRole('button', { name: 'Calculer' }).click()
  await expect(page.getByText('Trace dessinée')).toBeVisible()
  const n = await page.evaluate(async () => {
    const m = (window as unknown as { __map: { getSource(id: string): { getData(): Promise<{ features: unknown[] }> } } }).__map
    return (await m.getSource('drawn').getData()).features.length
  })
  expect(n).toBe(1)
})

test('chaque activite garde ses reglages', async ({ page }) => {
  const bodies: { profile: Record<string, unknown> }[] = []
  await page.addInitScript(() => localStorage.getItem('alpineroute.hikerProfile')
    ?? localStorage.setItem('alpineroute.hikerProfile', JSON.stringify({ max_grade: 2, glacier: false, climbing: false })))
  await calculate(page, bodies)
  // un profil d'avant cette version est un profil de randonnee
  await expect(page.getByRole('radio', { name: 'Randonnée' })).toHaveAttribute('aria-checked', 'true')
  await page.getByRole('radio', { name: 'Alpinisme' }).click()
  await chooseAlpinism(page)
  await page.getByRole('radio', { name: 'Randonnée' }).click()
  await page.getByRole('button', { name: 'Calculer' }).click()
  await expect.poll(() => bodies.length).toBe(1)
  expect(bodies[0].profile).toMatchObject({ activity: 'hiking', max_grade: 2 })
})
