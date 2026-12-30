import type { Page, Route } from '@playwright/test'

// png 1x1 transparent pour toutes les tuiles raster
export const PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==',
  'base64',
)

const EMPTY_FC = { type: 'FeatureCollection', features: [] }

// coupe tout le reseau externe + repond a l'api ; extra = routes /api specifiques au test
export async function mockNetwork(page: Page, extra: Record<string, unknown | ((r: Route) => unknown)> = {}) {
  // latence des tuiles : le style reste "en chargement" un moment, comme en vrai
  await page.route(/data\.geopf\.fr/, async r => {
    await new Promise(res => setTimeout(res, 250))
    await r.fulfill({ status: 200, contentType: 'image/png', body: PNG }).catch(() => {})
  })
  // terrain maptiler : 404, maplibre ignore la tuile
  await page.route(/api\.maptiler\.com/, r => r.fulfill({ status: 404, body: '' }))
  await page.route(/nominatim\.openstreetmap\.org/, r => r.fulfill({ status: 200, contentType: 'application/json', body: '[]' }))

  await page.route('**/api/**', route => {
    const url = new URL(route.request().url())
    const path = url.pathname.replace(/^\/api\/v1/, '')
    if (path in extra) {
      const v = extra[path]
      if (typeof v === 'function') return v(route)
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(v) })
    }
    if (path === '/routes') return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ routes: [], total: 0 }) })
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
export async function chooseAlpinism(page: Page) {
  const dialog = page.getByRole('dialog', { name: "Profil d'alpinisme" })
  await dialog.getByRole('radio', { name: /^T6/ }).click()
  await dialog.getByRole('radiogroup', { name: 'Glacier' }).getByRole('radio', { name: 'Oui' }).click()
  await dialog.getByRole('radiogroup', { name: 'Escalade et via ferrata' }).getByRole('radio', { name: 'Oui' }).click()
  await dialog.getByRole('button', { name: 'Valider' }).click()
}
