// neige : ce que dit le marcheur, le jour qui n'apparait que de pres, l'image et son repli
import { test, expect } from '@playwright/test'
import { alert, calcMocks, open, openAside, part, place, result } from './mocks'

const IMAGE = { code: 'snow_image', message: 'Image satellite le 28 décembre, valable quelques jours.' }

test('conditions et jour partent avec la demande et survivent au rechargement', async ({ page }) => {
  const bodies: { month: number; date?: string; conditions?: string }[] = []
  await page.clock.setFixedTime(new Date('2026-12-30T10:00:00'))
  const seen = { days: ['2026-12-28'], snow_m: 800, bare_m: 1000, unknown_m: 200 }
  await open(page, calcMocks(result({ snow_image: seen, segments: [part(0, 0.8, { snow_likely: true, snow_seen: 'snow' }), part(0.8, 2)],
    warnings: [{ code: 'snow_possible', message: 'Neige vue par satellite.' }, IMAGE] }), bodies))
  const snow = page.getByLabel('Neige sur place'), month = page.getByLabel('Mois'), day = page.getByLabel('Jour (facultatif)')
  await expect(snow).toHaveValue('')                 // rien ne suppose un terrain sec
  await expect(day).toHaveCount(0)                   // juillet est loin
  await month.selectOption('1')
  await expect(day).toHaveAttribute('max', '2027-01-14')
  await expect(page.getByText('valable quelques jours')).toBeVisible()
  await day.fill('2027-01-03')
  await snow.selectOption('snowy')
  await page.reload()
  await expect(day).toHaveValue('2027-01-03')
  await expect(snow).toHaveValue('snowy')
  await page.waitForFunction(() => (window as unknown as { __map?: { loaded(): boolean } }).__map?.loaded())
  await place(page)
  await page.getByRole('button', { name: 'Calculer' }).click()
  await expect(alert(page, 'Neige vue le 28/12/2026 sur 800 m')).toBeVisible()      // a surveiller, pas repliee
  expect(bodies[0]).toMatchObject({ month: 1, date: '2027-01-03', conditions: 'snowy' })
  await page.getByRole('button', { name: 'Modifier le trajet' }).click()
  await month.selectOption('7')                      // le jour part avec le mois
  await expect(day).toHaveCount(0)
  await expect(page).not.toHaveURL(/day=/)
})

test('sans image utilisable, la regle par mois et on le dit', async ({ page }) => {
  await open(page, calcMocks(result({ snow_image: { days: [], snow_m: 0, bare_m: 0, unknown_m: 0 },
    warnings: [{ code: 'snow_image', message: "Pas d'image de neige utilisable pour le 3 janvier." }] })))
  await place(page)
  await page.getByRole('button', { name: 'Calculer' }).click()
  await openAside(page)
  await expect(alert(page, "Pas d'image de neige pour ce jour")).toBeVisible()
})
