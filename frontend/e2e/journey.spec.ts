// parcours de bout en bout : telephone, build, reponse inattendue
import { test, expect } from '@playwright/test'
import { calcMocks, calculate, detail, distance, gpxFile, history, mockNetwork, open, openSaved, openSettings, place, result } from './mocks'

test('au telephone : calcul, lecture, export', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  const sent: unknown[] = []
  await open(page, { ...calcMocks(result()), '/export/gpx': gpxFile(sent) })
  await calculate(page)
  await expect(distance(page)).toContainText('3,7 km')
  const file = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Exporter' }).click()
  expect((await file).suggestedFilename()).toMatch(/\.gpx$/)
  // la feuille passe par ses trois hauteurs, au doigt comme au clavier
  const grab = page.getByRole('button', { name: /la fiche/ })
  const top = async () => (await grab.boundingBox())!.y
  const middle = await top()
  await grab.press('Enter')
  await expect.poll(top).toBeLessThan(middle - 100)
  await grab.press('Enter')
  await expect.poll(top).toBeGreaterThan(middle + 100)
  // posee : pendant l'animation, la poignee glisse sous la souris
  let last = -1
  await expect.poll(async () => { const now = await top(), still = now === last; last = now; return still }).toBe(true)
  const box = (await grab.boundingBox())!
  await page.mouse.move(box.x + box.width / 2, box.y + 10)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width / 2, box.y - 150, { steps: 4 })
  await page.mouse.up()
  await expect.poll(top).toBeCloseTo(middle, -1)
  await expect(distance(page)).toBeVisible()
  await page.screenshot({ path: 'test-results/phone.png' })
})

test('le build calcule et exporte sous la csp de nginx', async ({ page }) => {
  const refused: string[] = []
  page.on('console', m => { if (/Content Security Policy/i.test(m.text())) refused.push(m.text()) })
  page.on('pageerror', e => refused.push(e.message))
  await page.addInitScript(() => {
    localStorage.setItem('alpineroute.hikerProfile', JSON.stringify({ max_grade: 4 }))
    localStorage.setItem('alpineroute.consent', '1')
  })
  await mockNetwork(page, { ...calcMocks(result()), '/export/gpx': gpxFile([]) })
  await page.goto('http://localhost:5181/')
  await expect(page.locator('canvas.maplibregl-canvas')).toBeVisible()
  await place(page)
  await page.getByRole('button', { name: 'Calculer' }).click()
  await expect(distance(page)).toContainText('3,7 km')
  await expect(page.locator('.recharts-surface').first()).toBeVisible()
  const file = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Exporter' }).click()
  await file
  expect(refused).toEqual([])
})

test('une reponse hors contrat ne vide pas l\'ecran', async ({ page }) => {
  await open(page, { ...history(), '/routes/1': { ...detail(), geojson: { type: 'Feature' } }, '/zones': '<html>' })
  await openSettings(page)
  await expect(page.getByRole('alert')).toHaveText('Réponse du serveur illisible. Réessayer plus tard.')
  await page.keyboard.press('Escape')
  await openSaved(page)
  await expect(page.getByRole('alert')).toHaveText('Réponse du serveur illisible. Réessayer plus tard.')
  await expect(page.getByRole('button', { name: 'Calculer' })).toBeVisible()
})
