import type { Page } from '@playwright/test'

// png 1x1 transparent pour toutes les tuiles raster
const PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==',
  'base64',
)

const EMPTY_FC = { type: 'FeatureCollection', features: [] }

// coupe tout le reseau externe + repond a l'api ; extra = routes /api specifiques au test
export async function mockNetwork(page: Page, extra: Record<string, unknown> = {}) {
  await page.route(/data\.geopf\.fr/, r => r.fulfill({ status: 200, contentType: 'image/png', body: PNG }))
  // terrain maptiler : 404, maplibre ignore la tuile
  await page.route(/api\.maptiler\.com/, r => r.fulfill({ status: 404, body: '' }))
  await page.route(/nominatim\.openstreetmap\.org/, r => r.fulfill({ status: 200, contentType: 'application/json', body: '[]' }))

  await page.route('**/api/**', route => {
    const url = new URL(route.request().url())
    const path = url.pathname.replace(/^\/api/, '')
    if (path in extra) return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(extra[path]) })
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
