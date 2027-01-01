import { test, expect } from '@playwright/test'
import { mockNetwork, waitMapIdle } from './mocks'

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
  const field = page.getByRole('combobox', { name: 'Départ' })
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
  const found = page.getByRole('option', { name: 'Chamonix-Mont-Blanc' })
  await expect(found).toContainText('Haute-Savoie')
  expect(geocode).toHaveLength(1)
  expect(external).toHaveLength(0)

  // Entree prend le premier lieu, sans nouvelle demande
  await field.press('Enter')
  await expect(field).toHaveValue('Chamonix-Mont-Blanc')
  await expect(page).toHaveURL(/#start=45.92000,6.87000/)
  expect(geocode).toHaveLength(1)
})

test('choisir l\'arrivee sur la carte, aux fleches', async ({ page }) => {
  await mockNetwork(page)
  await page.goto('/')
  await waitMapIdle(page)
  const field = page.getByRole('combobox', { name: 'Arrivée' })
  await field.focus()
  await field.press('ArrowDown')
  await field.press('Enter')
  await expect(page.getByText("Toucher la carte pour placer l'arrivée")).toBeVisible()
  await page.mouse.click(800, 400)
  await expect(field).toHaveValue(/^45\.\d+, 6\.\d+$/)
  await expect(page.getByRole('combobox', { name: 'Départ' })).toHaveValue('')
})
