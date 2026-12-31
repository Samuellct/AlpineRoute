import { test, expect } from '@playwright/test'
import type { Page } from '@playwright/test'
import { calcMocks, chooseAlpinism, detail, feature, gpxFile, history, open as openApp, place, result } from './mocks'

const SNOW = { code: 'snow_possible', message: 'Neige probable en janvier dès 1200 m, sur 2,1 km du tracé. Le calcul suppose un terrain sec.' }
const STEEP = { code: 'steep_passages', message: 'Pente de plus de 45° : 30 m <au total>.' }
const NO_ROUTE = { code: 'no_route_in_profile', message: 'Aucun itinéraire dans votre profil. Itinéraire hors profil : glacier.' }
const oop = feature({ rank: 1, out_of_profile: [{ reason: 'glacier', km: 2 }, { reason: 'zone', km: 0.2 }], warnings: [STEEP, SNOW] })

const open = (page: Page, bodies: unknown[] = [], exported: unknown[] = [], profile: object | null = null) => openApp(page, {
  '/export/gpx': gpxFile(exported),
  ...calcMocks(result({}, {
    status: 'out_of_profile', route: null, routes: [oop], n_routes: 1, warnings: [NO_ROUTE, STEEP, SNOW],
  }), bodies),
  ...history(detail({}, { name: 'Gardé', warnings: [SNOW] })),
}, { profile })

test('premier calcul : T2 propose, puis export hors profil', async ({ page }) => {
  const bodies: { profile: Record<string, unknown> }[] = []
  const exported: { name: string; stale: boolean; route: { properties: { rank: number } }; warnings: { message: string }[] }[] = []
  await open(page, bodies, exported)
  await place(page)
  await page.getByRole('button', { name: 'Calculer' }).click()
  const dialog = page.getByRole('dialog', { name: 'Profil de randonnée' })
  await expect(dialog.getByRole('radio', { name: 'T2 Sentier continu, parfois raide' })).toBeChecked()
  await dialog.getByRole('button', { name: 'Valider' }).click()
  await expect(page.getByText(SNOW.message)).toBeVisible()
  expect(bodies[0].profile).toEqual({ activity: 'hiking', max_grade: 2, glacier: false, climbing: false })

  // le panneau du profil altimetrique recouvre les boutons a cette hauteur
  await page.getByRole('button', { name: 'Masquer le profil' }).click()
  await expect(page.getByText('Tracé non vérifié sur le terrain')).toBeVisible()
  const wait = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Export GPX' }).click()
  expect((await wait).suggestedFilename()).toMatch(/^AlpineRoute_.*\.gpx$/)
  expect(exported).toHaveLength(1)
  expect(exported[0]).toMatchObject({ stale: false, route: { properties: { rank: 1 } } })
  expect(exported[0].warnings.map(w => w.message)).toContain(SNOW.message)
  await expect(page.getByRole('button', { name: 'Export GeoJSON' })).toHaveCount(0)
})

test('alpinisme : rien n\'est accorde sans choix', async ({ page }) => {
  // ancien enregistrement : T6 pose par un simple clic
  await open(page, [], [], {
    version: undefined, activity: 'hiking', max_grade: 3, glacier: false, climbing: false,
    by_activity: { alpinism: { activity: 'alpinism', max_grade: 6, glacier: true, climbing: true } },
  })
  const alpinism = page.getByRole('radio', { name: 'Alpinisme' })
  await alpinism.click()
  const dialog = page.getByRole('dialog', { name: "Profil d'alpinisme" })
  await expect(dialog.getByRole('radio', { checked: true })).toHaveCount(0)
  await expect(dialog.getByRole('button', { name: 'Valider' })).toBeDisabled()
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
})

test('un itineraire recharge garde ses avertissements', async ({ page }) => {
  await open(page)
  await page.getByRole('button', { name: 'Historique' }).click()
  await page.getByRole('button', { name: 'Gardé', exact: true }).click()
  await expect(page.getByText(SNOW.message)).toBeVisible()
})
