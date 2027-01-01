// dessiner une zone : elle est nommee puis rangee, et ne pose aucun point au passage
import { test, expect } from '@playwright/test'
import type { Route } from '@playwright/test'
import { json, open, openSettings } from './mocks'

for (const width of [1280, 390]) {
  test(`dessiner une zone ne pose ni depart ni arrivee, ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 })
    const zones: Record<string, unknown>[] = []
    await open(page, { '/zones': (r: Route) => {
      if (r.request().method() !== 'POST') return json(r, { zones: zones.map((z, i) => ({ ...z, id: i + 1, created_at: '', active: 1 })), count: zones.length })
      zones.push(r.request().postDataJSON())
      return json(r, { status: 'created', id: 1 }, 201)
    } })
    await openSettings(page)
    await page.getByRole('button', { name: 'Dessiner une zone' }).click()
    await expect(page.getByText('Toucher pour poser un coin')).toBeVisible()
    await page.waitForTimeout(600)
    const x = width * 0.45, y = 560
    for (const [dx, dy] of [[0, 0], [90, 0], [90, 80], [0, 80], [0, 80]]) {
      await page.mouse.move(x + dx, y + dy)
      await page.mouse.click(x + dx, y + dy)
      await page.waitForTimeout(350)
    }
    const dialog = page.getByRole('dialog', { name: 'Nouvelle zone' })
    await dialog.getByLabel('Nom').fill('Couloir')
    await dialog.getByRole('button', { name: 'Enregistrer' }).click()
    await expect(dialog).toHaveCount(0)
    for (const name of ['Départ', 'Arrivée']) await expect(page.getByRole('combobox', { name })).toHaveValue('')
    await openSettings(page)
    await expect(page.getByRole('button', { name: 'Supprimer Couloir' })).toBeVisible()
    expect(zones[0]).toMatchObject({ name: 'Couloir', zone_type: 'forbidden' })
  })
}

test('annuler un dessin, et un point a choisir sur la carte', async ({ page }) => {
  await open(page)
  const hint = page.getByText('Toucher pour poser un coin')
  const start = async () => {
    await openSettings(page)
    await page.getByRole('button', { name: 'Dessiner une zone' }).click()
    await expect(hint).toBeVisible()
  }
  await start()
  await page.keyboard.press('Escape')
  await expect(hint).toHaveCount(0)
  await start()
  await page.getByRole('button', { name: 'Annuler' }).click()
  await expect(hint).toHaveCount(0)

  // le clic suivant repose bien un point
  await page.mouse.click(760, 400)
  const from = page.getByRole('combobox', { name: 'Départ' })
  await expect(from).not.toHaveValue('')
  const before = await from.inputValue()
  await from.click()
  await page.getByRole('option', { name: 'Choisir sur la carte' }).click()
  await expect(page.getByText('Toucher la carte pour placer le départ')).toBeVisible()
  await page.keyboard.press('Escape')
  await page.mouse.click(700, 300)
  await expect(from).toHaveValue(before)
})
