import { test, expect } from '@playwright/test'
import type { Page } from '@playwright/test'
import { alert, calcMocks, chooseAlpinism, detail, feature, gpxFile, history, open as openApp, openAside, openSaved, openSettings, place, result, waitMapIdle } from './mocks'

const SNOW = { code: 'snow_possible', message: 'Neige probable en janvier dès 1200 m, sur 2,1 km du tracé. Le calcul suppose un terrain sec.' }
const STEEP = { code: 'steep_passages', message: 'Pente de plus de 45° : 30 m <au total>.' }
const NO_ROUTE = { code: 'no_route_in_profile', message: 'Aucun itinéraire dans ton profil. Itinéraire hors profil : glacier.' }
const oop = feature({ rank: 1, out_of_profile: [{ reason: 'glacier', km: 2 }, { reason: 'zone', km: 0.2 }], warnings: [STEEP, SNOW] })

const open = (page: Page, bodies: unknown[] = [], exported: unknown[] = [], profile: object | null = null) => openApp(page, {
  '/export/gpx': gpxFile(exported),
  ...calcMocks(result({}, {
    status: 'out_of_profile', route: null, routes: [oop], n_routes: 1, warnings: [NO_ROUTE, STEEP, SNOW],
  }), bodies),
  ...history(detail({}, { name: 'Gardé', warnings: [SNOW] })),
}, { profile })

test('premier calcul : niveau et accord d\'abord, puis export hors profil', async ({ page }) => {
  const bodies: { profile: Record<string, unknown> }[] = []
  const exported: { name: string; stale: boolean; route: { properties: { rank: number } }; warnings: { message: string }[] }[] = []
  await open(page, bodies, exported)
  await place(page)
  const start = page.getByRole('button', { name: 'Calculer' })
  await start.click()
  const dialog = page.getByRole('dialog', { name: 'Ton niveau en randonnée' })
  await expect(dialog.getByRole('radio', { name: 'T2 Sentier continu, parfois raide' })).toBeChecked()
  await expect(dialog.getByText("sans voir l'état du terrain")).toBeVisible()
  await page.keyboard.press('Escape')            // renoncer : rien ne part, le focus revient au bouton
  await expect(dialog).toHaveCount(0)
  await expect(start).toBeFocused()
  expect(bodies).toHaveLength(0)
  await start.click()
  await dialog.getByRole('button', { name: 'Calculer' }).click()
  await expect(alert(page, 'Aucun itinéraire dans ton profil : glacier, zone interdite')).toBeVisible()
  expect(bodies[0].profile).toEqual({ activity: 'hiking', max_grade: 2, glacier: false, climbing: false })
  await openAside(page)
  const snow = alert(page, 'Neige probable')
  await snow.getByRole('button').click()
  await expect(snow).toContainText(SNOW.message)

  const wait = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Exporter' }).click()
  expect((await wait).suggestedFilename()).toMatch(/^Izardo_.*\.gpx$/)
  expect(exported).toHaveLength(1)
  expect(exported[0]).toMatchObject({ stale: false, route: { properties: { rank: 1 } } })
  expect(exported[0].warnings.map(w => w.message)).toContain(SNOW.message)
  await page.getByText('Détails du calcul').click()
  await expect(page.getByRole('button', { name: 'Export GeoJSON' })).toHaveCount(0)
})

test('accord absent ou ancien : redemande avant de calculer', async ({ page }) => {
  for (const old of [null, '0']) {
    const bodies: unknown[] = []
    await openApp(page, calcMocks(result(), bodies), { consent: false })
    await page.evaluate(v => v === null ? localStorage.removeItem('alpineroute.consent') : localStorage.setItem('alpineroute.consent', v), old)
    await place(page)
    await page.getByRole('button', { name: 'Calculer' }).click()
    const dialog = page.getByRole('dialog', { name: 'Ton niveau en alpinisme' })
    await expect(dialog.getByRole('radio', { name: /^T6/ })).toBeChecked()
    expect(bodies).toHaveLength(0)
    await dialog.getByRole('button', { name: 'Calculer' }).click()
    await expect.poll(() => bodies.length).toBe(1)
  }
})

test('alpinisme : rien n\'est accorde sans choix', async ({ page }) => {
  // ancien enregistrement : T6 pose par un simple clic
  await open(page, [], [], {
    version: undefined, activity: 'hiking', max_grade: 3, glacier: false, climbing: false,
    by_activity: { alpinism: { activity: 'alpinism', max_grade: 6, glacier: true, climbing: true } },
  })
  const alpinism = page.getByRole('radio', { name: 'Alpinisme' })
  await alpinism.click()
  const dialog = page.getByRole('dialog', { name: 'Ton niveau en alpinisme' })
  await expect(dialog.getByRole('radio', { checked: true })).toHaveCount(0)
  await expect(dialog.getByRole('button', { name: 'Valider' })).toBeDisabled()
  await expect(dialog.getByLabel('Pente maximale hors sentier')).toHaveValue('45')
  await expect(dialog.getByLabel('Hauteur des ressauts')).toHaveValue('30')
  await page.mouse.click(5, 5) // annule
  await expect(alpinism).toHaveAttribute('aria-checked', 'false')

  await alpinism.click()
  await chooseAlpinism(page)
  await expect(alpinism).toHaveAttribute('aria-checked', 'true')
  await page.getByRole('radio', { name: 'Randonnée' }).click()
  await alpinism.click() // deja regle : plus de question
  await expect(dialog).toHaveCount(0)
  await page.reload()
  await expect(alpinism).toHaveAttribute('aria-checked', 'true')
  await openSettings(page)
  await expect(page.getByRole('radio', { name: /^T6/ })).toBeChecked()
  await expect(page.getByRole('switch', { name: 'Glacier' })).toBeChecked()
})

test('un itineraire recharge garde ses avertissements', async ({ page }) => {
  await open(page)
  await openSaved(page, 'Gardé')
  await openAside(page)
  await expect(alert(page, 'Neige probable')).toBeVisible()
})

test('reglages fins : envoyes au calcul, gardes par activite apres rechargement', async ({ page }) => {
  const bodies: { profile: Record<string, unknown>; acclimatized: boolean }[] = []
  await openApp(page, calcMocks(result(), bodies))
  await openSettings(page)
  await page.getByRole('button', { name: 'Plus de réglages' }).click()
  await page.getByLabel('Pente maximale hors sentier').selectOption('40')
  await page.getByLabel('Hauteur des ressauts').selectOption('10')
  await page.getByRole('switch', { name: 'Éviter le glacier' }).uncheck()
  await page.getByRole('switch', { name: 'Rester sur les sentiers' }).check()
  await page.getByLabel('Allure').selectOption('Lente')
  await page.getByRole('switch', { name: "Acclimaté à l'altitude" }).uncheck()
  await page.getByRole('radio', { name: 'Randonnée' }).click()          // l'autre activite a les siens
  await expect(page.getByLabel('Pente maximale hors sentier')).toHaveValue('')
  await expect(page.getByRole('switch', { name: 'Éviter le glacier' })).toHaveCount(0)
  await page.getByRole('radio', { name: 'Alpinisme' }).click()
  await page.evaluate(() => window.history.replaceState(null, '', location.pathname))
  await page.reload()
  await waitMapIdle(page)
  await place(page)
  await page.getByRole('button', { name: 'Calculer' }).click()
  await expect.poll(() => bodies.length).toBe(1)
  expect(bodies[0].profile).toMatchObject({ max_slope_deg: 40, max_step_m: 10, avoid_glacier: false, stay_on_trails: true, pace: 0.8 })
  expect(bodies[0].acclimatized).toBe(false)
  // plus de glacier accepte : plus de reglage de glacier, le serveur le refuserait
  await openSettings(page)
  await page.getByRole('switch', { name: 'Glacier', exact: true }).uncheck()
  await page.getByRole('button', { name: 'Recalculer' }).click()
  await expect.poll(() => bodies.length).toBe(2)
  expect(bodies[1].profile).not.toHaveProperty('avoid_glacier')
})
