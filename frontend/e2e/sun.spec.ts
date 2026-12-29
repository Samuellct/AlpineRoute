import { test, expect } from '@playwright/test'
import { chooseAlpinism, mockNetwork, waitMapIdle } from './mocks'
import routeDetail from './fixtures/route.json' with { type: 'json' }

// soleil de 10 h a 16 h seulement, sur les deux troncons
const day = Array.from({ length: 48 }, (_, k) => (k >= 20 && k <= 32 ? 1 : 0))
const detail = {
  ...routeDetail,
  geojson: {
    ...routeDetail.geojson,
    properties: {
      ...routeDetail.geojson.properties, distance_km: 3.72,
      duration: { activity: 'alpinism', moving_h: 1.1, p25_h: 1.6, p50_h: 2, p75_h: 2.42, p90_h: 3.85 },
      daylight: { month: 7, sunrise_h: 6, sunset_h: 21 },
      sun: {
        slot_h: 0.5,
        segments: [
          { from_km: 0, to_km: 1.86, at: 0.25, sun: day },
          { from_km: 1.86, to_km: 3.72, at: 0.75, sun: day },
        ],
      },
    },
  },
}

test('la bande de soleil suit l\'heure de depart, sans nouveau calcul', async ({ page }) => {
  let posts = 0
  page.on('request', r => { if (r.method() === 'POST') posts++ })
  await mockNetwork(page, { '/routes': { routes: [detail], total: 1 }, '/routes/1': detail })
  await page.goto('/')
  await waitMapIdle(page)
  await expect(page.getByLabel('Heure de départ')).toHaveValue('08:00')
  await page.getByRole('radio', { name: 'Alpinisme' }).click()
  await chooseAlpinism(page)
  await expect(page.getByLabel('Heure de départ')).toHaveValue('05:00')

  await page.getByRole('button', { name: 'Historique' }).click()
  await page.getByText('Route #1').click()
  const parts = page.getByTestId('sun-band').locator('div')
  await expect(parts).toHaveCount(2)
  const colors = () => parts.evaluateAll(els => els.map(e => getComputedStyle(e).backgroundColor))
  const NIGHT = 'rgb(11, 17, 32)', SHADE = 'rgb(51, 65, 85)', SUN = 'rgb(253, 224, 71)'
  expect(await colors()).toEqual([NIGHT, SHADE])         // 5 h 30 puis 6 h 30
  await page.getByLabel('Heure de départ').fill('08:45') // 9 h 15 puis 10 h 15
  await expect.poll(colors).toEqual([SHADE, SUN])
  expect(posts).toBe(0)

  await expect(page.getByText('1 h 35 à 2 h 30')).toBeVisible()
  await expect(page.getByText('3 h 50', { exact: true })).toBeVisible()
  const limit = page.getByText('17 h 00')
  await expect(limit).not.toHaveClass(/amber/)
  await page.getByLabel('Heure de départ').fill('17:30')
  await expect(limit).toHaveClass(/amber/)       // trop tard pour rentrer de jour
})
