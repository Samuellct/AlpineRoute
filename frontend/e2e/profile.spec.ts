import { test, expect } from '@playwright/test'
import type { Page, Route } from '@playwright/test'
import { chooseAlpinism, mockNetwork, waitMapIdle } from './mocks'
import { gpxFile } from './calc'
import routeDetail from './fixtures/route.json' with { type: 'json' }

const JOB = 'c3f1c2d4e5b60718293a4b5c6d7e8f92'
const SNOW = { code: 'snow_possible', message: 'Neige probable en janvier dès 1200 m, sur 2,1 km du tracé. Le calcul suppose un terrain sec.' }
const STEEP = { code: 'steep_passages', message: 'Pente de plus de 45° : 30 m <au total>.' }
const NO_ROUTE = { code: 'no_route_in_profile', message: 'Aucun itinéraire dans votre profil. Itinéraire hors profil : glacier.' }
const oop = {
  ...routeDetail.geojson,
  properties: {
    ...routeDetail.geojson.properties, distance_km: 3.72, rank: 1,
    out_of_profile: [{ reason: 'glacier', km: 2 }, { reason: 'zone', km: 0.2 }], warnings: [STEEP, SNOW],
  },
}

async function open(page: Page, bodies: unknown[] = [], exported: unknown[] = []) {
  await mockNetwork(page, {
    '/export/gpx': gpxFile(exported),
    '/jobs': (r: Route) => {
      bodies.push(r.request().postDataJSON())
      return r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ job_id: JOB }) })
    },
    [`/jobs/${JOB}/events`]: (r: Route) => r.fulfill({
      status: 200, contentType: 'text/event-stream',
      body: `data: ${JSON.stringify({ progress: 100, step: 'done', message: '', status: 'completed', result: {
        status: 'out_of_profile', route: null, routes: [oop], n_routes: 1, computation_time_s: 1, strategy: 'raster',
        job_id: JOB, warnings: [NO_ROUTE, STEEP, SNOW] } })}\n\n`,
    }),
    '/routes': { routes: [{ ...routeDetail, geojson: undefined, name: 'Gardé' }], count: 1 },
    [`/routes/${routeDetail.id}`]: { ...routeDetail, warnings: [SNOW] },
  })
  await page.goto('/')
  await waitMapIdle(page)
}

async function place(page: Page) {
  const box = (await page.locator('canvas.maplibregl-canvas').boundingBox())!
  await page.mouse.click(box.x + box.width * 0.45, box.y + box.height * 0.5)
  await page.mouse.click(box.x + box.width * 0.55, box.y + box.height * 0.4)
}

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
  await page.addInitScript(() => localStorage.getItem('alpineroute.hikerProfile') ?? localStorage.setItem('alpineroute.hikerProfile', JSON.stringify({
    activity: 'hiking', max_grade: 3, glacier: false, climbing: false,
    by_activity: { alpinism: { activity: 'alpinism', max_grade: 6, glacier: true, climbing: true } },
  })))
  await open(page)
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
