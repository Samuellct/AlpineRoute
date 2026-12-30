// liste des itineraires : nom de la course, ecart de duree, selection
import { test, expect } from '@playwright/test'
import { calcMocks, calculate, distance, feature, open, result } from './calc'

const during = (p50_h: number) => ({ activity: 'alpinism', moving_h: p50_h / 1.8, p25_h: p50_h * 0.8, p50_h, p75_h: p50_h * 1.2, p90_h: p50_h * 2 })
const COURSE = 'Aiguille du Midi vers Pointe Helbronner'
const main = feature({ route_index: 0, duration: during(3.5), distance_km: 6.2 })
const course = feature({ route_index: 1, duration: during(4), distance_km: 6.1, variant_name: COURSE })
const refused = feature({ route_index: 2, duration: during(3), distance_km: 5, out_of_profile: [{ reason: 'slope', km: 0.04 }] })
const three = { ...result({}, { n_routes: 3 }), route: main, routes: [main, course, refused] }

for (const width of [1280, 390]) {
  test(`choisir un itineraire dans la liste, ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 800 })
    await open(page, calcMocks(three))
    await calculate(page)
    const row = (name: string) => page.getByRole('button', { name })
    await expect(row('Itinéraire 1')).toContainText('3 h 30')
    await expect(row('Itinéraire 1')).toHaveAttribute('aria-pressed', 'true')
    await expect(row(COURSE)).toContainText('+ 30 min')
    await expect(row('Itinéraire 3')).toContainText('hors profil')
    await expect(row('Itinéraire 3')).toContainText('− 30 min')
    await row(COURSE).click()
    await expect(row(COURSE)).toHaveAttribute('aria-pressed', 'true')
    await expect(distance(page)).toContainText('6.1 km')
    await expect(page.getByText('Traces GPX')).toBeVisible()
    await page.screenshot({ path: `test-results/choice-${width}.png` })
  })
}

test('un seul itineraire : pas de liste', async ({ page }) => {
  await open(page, calcMocks(result()))
  await calculate(page)
  await expect(page.getByText('Résultats')).toBeVisible()
  await expect(page.getByRole('button', { name: /^Itinéraire/ })).toHaveCount(0)
})
