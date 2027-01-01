// reseau simule, resultats types par le contrat, gestes communs aux parcours
import type { Page, Route } from '@playwright/test'
import type { HikerProfile, JobState, MapFile, RouteDetail, RouteFeature, RouteProperties, RouteResult, RouteSummary, TrackSegment } from '../src/types'
import { readFileSync } from 'node:fs'
import saved from './fixtures/route.json' with { type: 'json' }

type Mock = unknown | ((r: Route) => unknown)

// png 1x1 transparent pour toutes les tuiles raster
export const PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==',
  'base64',
)

const EMPTY_FC = { type: 'FeatureCollection', features: [] }

// fichiers de carte tout petits, servis par morceaux comme le vrai serveur
const bounds = [5.3, 43.6, 8, 46.6]
const file = (name: string): MapFile => ({
  url: `/v1/map/${name}.pmtiles`, bytes: 1, bounds, fine_bounds: [6.64, 45.68, 7.06, 46], date: '2026-12-23', sources: {}, licence: '',
})
export const MAP = { basemap: file('basemap'), relief: file('relief') }

async function ranged(route: Route, path: string) {
  await new Promise(res => setTimeout(res, 100))
  const body = readFileSync(new URL(`./fixtures/${path.split('/').pop()}`, import.meta.url))
  const [from, to] = (route.request().headers().range ?? '').replace('bytes=', '').split('-').map(Number)
  const part = body.subarray(from, Math.min(to + 1, body.length))
  // la page a pu changer de fond entre-temps
  return route.fulfill({ status: 206, body: part, headers: { 'content-range': `bytes ${from}-${from + part.length - 1}/${body.length}`, etag: '"1"' } }).catch(() => {})
}

// coupe tout le reseau externe + repond a l'api ; extra = routes /api specifiques au test
export async function mockNetwork(page: Page, extra: Record<string, Mock> = {}) {
  // latence des tuiles : le style reste "en chargement" un moment, comme en vrai
  await page.route(/data\.geopf\.fr/, async r => {
    await new Promise(res => setTimeout(res, 250))
    await r.fulfill({ status: 200, contentType: 'image/png', body: PNG }).catch(() => {})
  })
  await page.route(/nominatim\.openstreetmap\.org/, r => r.fulfill({ status: 200, contentType: 'application/json', body: '[]' }))

  await page.route(/^http:\/\/[^/]+\/api\//, route => {
    const url = new URL(route.request().url())
    const path = url.pathname.replace(/^\/api\/v1/, '')
    if (path in extra) {
      const v = extra[path]
      if (typeof v === 'function') return v(route)
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(v) })
    }
    if (path === '/map') return route.fulfill({ json: MAP })
    if (path.endsWith('.pmtiles')) return ranged(route, path)
    if (path === '/routes') return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ routes: [], count: 0 }) })
    if (path === '/zones') return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ zones: [], count: 0 }) })
    if (path === '/glaciers' || path.endsWith('/geojson')) {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(EMPTY_FC) })
    }
    return route.fulfill({ status: 404, contentType: 'application/json', body: '{"detail":"mock"}' })
  })
}

// attend que la carte soit chargee et au repos
export async function waitMapIdle(page: Page) {
  await page.waitForFunction(() => {
    const m = (window as unknown as { __map?: { loaded(): boolean } }).__map
    return !!m && m.loaded()
  })
}

// premier passage en alpinisme : tout est a choisir
export async function chooseAlpinism(page: Page, button = 'Valider') {
  const dialog = page.getByRole('dialog', { name: 'Ton niveau en alpinisme' })
  await dialog.getByRole('radio', { name: /^T6/ }).check()
  await dialog.getByRole('radiogroup', { name: 'Glacier' }).getByRole('radio', { name: 'Oui' }).check()
  await dialog.getByRole('radiogroup', { name: 'Escalade et via ferrata' }).getByRole('radio', { name: 'Oui' }).check()
  await dialog.getByRole('button', { name: button }).click()
}

// ---- reponses ----

export const detail = (props: Partial<RouteProperties> = {}, extra: Partial<RouteDetail> = {}): RouteDetail =>
  ({ ...(saved as RouteDetail), geojson: feature(props), ...extra })
export function summary(d: RouteDetail = detail()): RouteSummary {
  const row: Partial<RouteDetail> = { ...d }
  delete row.geojson
  delete row.warnings
  return row as RouteSummary
}
export const history = (d: RouteDetail = detail()) => ({
  '/routes': { routes: [summary(d)], count: 1 }, [`/routes/${d.id}`]: d,
})

export const feature = (props: Partial<RouteProperties> = {}): RouteFeature => ({
  ...(saved.geojson as RouteFeature), properties: { ...saved.geojson.properties, distance_km: 3.72, ...props },
})
export const result = (props: Partial<RouteProperties> = {}, extra: Partial<RouteResult> = {}): RouteResult => ({
  status: 'ok', computation_time_s: 1, strategy: 'raster', route: feature(props),
  decision: { branch: null, reason: '', fallbacks: [] },
  validity: { profile: null, month: 7, snow_rule: '', edition: null, relief: null, osm_date: null, glaciers: null, elevation_source: '' },
  ...extra,
})
export const done = (res: RouteResult): JobState => ({ progress: 100, step: 'done', message: '', status: 'completed', seq: 9, result: res })

export const json = (r: Route, body: unknown, status = 200) => r.fulfill({ status, json: body })
export const sse = (r: Route, msg: JobState) => r.fulfill({
  contentType: 'text/event-stream', body: `data: ${JSON.stringify(msg)}\n\n`,
})
export const calcMocks = (res: RouteResult, sent: unknown[] = []) => ({
  '/jobs': (r: Route) => { sent.push(r.request().postDataJSON()); return json(r, { job_id: 'a' }, 202) },
  '/jobs/a/events': (r: Route) => sse(r, done(res)),
})
// le serveur ecrit le GPX ; sent recoit les demandes
export const gpxFile = (sent: unknown[]) => (r: Route) => {
  sent.push(r.request().postDataJSON())
  return r.fulfill({ contentType: 'application/gpx+xml', body: '<gpx/>' })
}

// ---- gestes ----

const EXPERT: HikerProfile = { activity: 'alpinism', max_grade: 6, glacier: true, climbing: true, max_slope_deg: 55, max_step_m: 60 }

// profile null : premiere visite, rien n'est enregistre
export async function open(page: Page, mocks: Record<string, Mock> = {}, { url = '/', profile = EXPERT as object | null, consent = true } = {}) {
  if (profile) {
    await page.addInitScript(([p, agreed]) => {
      if (!localStorage.getItem('alpineroute.hikerProfile')) localStorage.setItem('alpineroute.hikerProfile', p)
      if (agreed && !localStorage.getItem('alpineroute.consent')) localStorage.setItem('alpineroute.consent', '1')
    }, [JSON.stringify({ version: 2, ...profile }), consent ? 'oui' : ''])
  }
  await mockNetwork(page, mocks)
  await page.goto(url)
  await waitMapIdle(page)
}

// depart et arrivee, la ou la saisie ne couvre pas la carte
export async function place(page: Page) {
  const { width, height } = page.viewportSize()!
  const [left, top] = width <= 760 ? [0, 0.55] : [340, 0.3]
  await page.mouse.click(left + (width - left) * 0.3, height * (top + 0.15))
  await page.mouse.click(left + (width - left) * 0.5, height * (top + 0.05))
}

export async function calculate(page: Page) {
  await place(page)
  await page.getByRole('button', { name: 'Calculer' }).click()
}

export const sheet = (page: Page) => page.getByRole('region', { name: 'Itinéraire' })
export const distance = (page: Page) => sheet(page).locator('.figures > div').filter({ hasText: 'Distance' })
export const passage = (page: Page, name: string | RegExp) => sheet(page).getByRole('group', { name: 'Détail' }).getByRole('button', { name })
export const alert = (page: Page, text: string | RegExp) => page.getByRole('list', { name: /^(Alertes|Bon à savoir)$/ }).getByRole('listitem').filter({ hasText: text })
// alertes sans danger immediat, repliees
export const openAside = (page: Page) => page.getByText('Bon à savoir').click()
export const openLayers = (page: Page) => page.getByRole('button', { name: 'Calques' }).click()
export const openSettings = (page: Page) => page.getByRole('button', { name: 'Réglages' }).click()
export async function openSaved(page: Page, name = '45.748, 7.011') {
  await page.getByRole('button', { name: 'Historique' }).click()
  await page.getByRole('button', { name: new RegExp(`^${name}`) }).click()
}
// un troncon type, a completer
export const part = (from_km: number, to_km: number, more: Partial<TrackSegment> = {}): TrackSegment => ({
  from_km, to_km, length_m: Math.round(1000 * (to_km - from_km)), kind: 'trail', source: 'osm', grade: 'T2', max_slope_deg: 30, beyond_profile_m: null,
  glacier: false, relief: 'lidar_1m', relief_edge: false, objective_hazards: 'not_assessed', snow_likely: false, ...more,
})
