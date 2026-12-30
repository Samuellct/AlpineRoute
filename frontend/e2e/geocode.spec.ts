import { test, expect } from '@playwright/test'
import { mockNetwork } from './mocks'

// 100 frappes : aucune requete de recherche ; Entree : une seule
test('recherche de lieu seulement a la validation', async ({ page }) => {
  await mockNetwork(page, {
    '/geocode': { results: [{ display_name: 'Chamonix-Mont-Blanc, Haute-Savoie', lat: '45.92', lon: '6.87' }] },
  })

  const geocode: string[] = []
  const external: string[] = []
  page.on('request', r => {
    const u = r.url()
    if (u.includes('/api/v1/geocode')) geocode.push(u)
    if (u.includes('nominatim')) external.push(u)
  })

  await page.goto('/')
  const field = page.getByPlaceholder('Rechercher un lieu...').first()
  await field.click()

  const word = 'Chamonix Mont Blanc '
  let typed = 0
  while (typed < 100) {
    await field.press(word[typed % word.length] === ' ' ? 'Space' : word[typed % word.length])
    typed++
  }
  await page.waitForTimeout(1500)
  expect(geocode).toHaveLength(0)

  await field.press('Enter')
  await expect(page.getByText('Chamonix-Mont-Blanc, Haute-Savoie')).toBeVisible()
  // Entree martelee dans la seconde : toujours une seule requete
  await field.press('Enter')
  await field.press('Enter')
  await page.waitForTimeout(500)
  expect(geocode).toHaveLength(1)
  expect(external).toHaveLength(0)

  await page.getByText('Chamonix-Mont-Blanc, Haute-Savoie').click()
  await expect(field).toHaveValue('45.92000, 6.87000')
})
