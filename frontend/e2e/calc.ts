import type { Page, Route } from '@playwright/test'
import { mockNetwork, waitMapIdle } from './mocks'
import routeDetail from './fixtures/route.json' with { type: 'json' }

type Props = Record<string, unknown>
export const feature = (props: Props = {}) => ({
  ...routeDetail.geojson, properties: { ...routeDetail.geojson.properties, distance_km: 3.72, ...props },
})
export const result = (props: Props = {}, extra: Props = {}) => ({
  status: 'ok', computation_time_s: 1, strategy: 'raster', route: feature(props), ...extra,
})
export const json = (r: Route, body: unknown, status = 200) => r.fulfill({ status, json: body })
export const sse = (r: Route, msg: Props) => r.fulfill({
  contentType: 'text/event-stream', body: `data: ${JSON.stringify(msg)}\n\n`,
})
// le serveur ecrit le GPX ; sent recoit les demandes
export const gpxFile = (sent: unknown[]) => (r: Route) => {
  sent.push(r.request().postDataJSON())
  return r.fulfill({ contentType: 'application/gpx+xml', body: '<gpx/>' })
}
export const done = (res: unknown) => ({ progress: 100, step: 'done', message: '', status: 'completed', result: res })

export const calcMocks = (res: unknown) => ({
  '/jobs': { job_id: 'a' },
  '/jobs/a/events': (r: Route) => sse(r, done(res)),
})

export async function open(page: Page, mocks: Parameters<typeof mockNetwork>[1], url = '/') {
  await page.addInitScript(() => localStorage.setItem('alpineroute.hikerProfile', JSON.stringify({
    version: 2, activity: 'alpinism', max_grade: 6, glacier: true, climbing: true,
  })))
  await mockNetwork(page, mocks)
  await page.goto(url)
  await waitMapIdle(page)
}

// depart et arrivee, dans la partie que le panneau ne couvre pas
export async function place(page: Page) {
  const { width, height } = page.viewportSize()!
  const left = width < 640 ? 325 : 400
  await page.mouse.click(left + (width - left) * 0.3, height * 0.5)
  await page.mouse.click(left + (width - left) * 0.5, height * 0.4)
}

export async function calculate(page: Page) {
  await place(page)
  await page.getByRole('button', { name: 'Calculer' }).click()
}

// valeur de la ligne Distance des resultats
export const distance = (page: Page) => page.getByText('Distance', { exact: true }).locator('..')
