// suivi du calcul : un seul a la fois, coupures, erreurs, resultat perime
import { readFileSync } from 'node:fs'
import { test, expect } from '@playwright/test'
import type { Page, Route } from '@playwright/test'
import { calcMocks, calculate, distance, done, json, open, result, sse } from './calc'
import routeDetail from './fixtures/route.json' with { type: 'json' }

const wait = (ms: number) => new Promise(r => setTimeout(r, ms))

// deux calculs de suite : a finit apres 4 s, b tout de suite
function race() {
  let n = 0
  const late = (ms: number, km: number) => async (r: Route) => {
    await wait(ms)
    await sse(r, done(result({ distance_km: km }))).catch(() => {}) // requete deja abandonnee
  }
  return {
    '/calculate-async': (r: Route) => json(r, { job_id: ++n === 1 ? 'a' : 'b' }),
    '/progress/a': late(4000, 99.99), '/progress/b': late(100, 22.22),
    '/routes': { routes: [{ ...routeDetail, geojson: undefined }], count: 1 }, '/routes/1': routeDetail,
  }
}

test('un calcul abandonne par Réinitialiser ne revient pas', async ({ page }) => {
  await open(page, race())
  await calculate(page)
  await expect(page.getByRole('button', { name: 'Calcul en cours' })).toBeVisible()
  await page.waitForTimeout(300)
  await page.getByRole('button', { name: 'Réinitialiser' }).click()
  await page.waitForTimeout(4500)
  await expect(distance(page)).toHaveCount(0)
})

test('un ancien calcul ne remplace pas le nouveau', async ({ page }) => {
  await open(page, race())
  await calculate(page)
  await page.waitForTimeout(300)
  await page.getByRole('button', { name: 'Historique' }).click()
  await page.getByText('Route #1').click()
  await page.getByRole('button', { name: 'Calculer' }).click()
  await expect(distance(page)).toContainText('22.22')
  await page.waitForTimeout(4500)
  await expect(distance(page)).toContainText('22.22')
})

test('changer d\'onglet n\'arrete pas le suivi', async ({ page }) => {
  await open(page, race())
  await calculate(page)
  await page.getByRole('button', { name: 'Historique' }).click()
  await page.waitForTimeout(4500)
  await page.getByRole('button', { name: 'Calcul', exact: true }).click()
  await expect(distance(page)).toContainText('99.99')
})

test('une coupure de 10 s ne perd pas le calcul', async ({ page }) => {
  let t0 = 0
  await open(page, {
    '/calculate-async': { job_id: 'a' },
    '/progress/a': (r: Route) => {
      t0 ||= Date.now()
      return Date.now() - t0 < 10_000 ? r.abort('internetdisconnected') : sse(r, done(result({ distance_km: 12.34 })))
    },
  })
  await calculate(page)
  await expect(distance(page)).toContainText('12.34', { timeout: 25_000 })
  expect(Date.now() - t0).toBeGreaterThan(10_000)
})

const ERRORS: { name: string; answer: (r: Route) => unknown; text: string }[] = [
  { name: '422 de fastapi', text: 'Saisie refusée par le serveur.',
    answer: r => json(r, { detail: [{ type: 'value_error', loc: ['body', 'start_lat'], msg: 'x' }] }, 422) },
  { name: '422 de l\'API', text: 'Saisie refusée : mois 13 inconnu.',
    answer: r => json(r, { detail: 'Saisie refusée : mois 13 inconnu.', code: 'invalid_input' }, 422) },
  { name: '429', text: 'Serveur occupé, réessayer dans une minute.', answer: r => json(r, { detail: 'Serveur occupé, réessayer dans une minute.', code: 'busy' }, 429) },
  { name: '502 du proxy', text: 'Serveur injoignable.', answer: r => r.fulfill({ status: 502, contentType: 'text/html', body: '<html>Bad Gateway</html>' }) },
  { name: 'reseau coupe', text: 'Serveur injoignable.', answer: r => r.abort('internetdisconnected') },
]
for (const e of ERRORS) {
  test(`erreur lisible : ${e.name}`, async ({ page }) => {
    await open(page, { '/calculate-async': e.answer })
    await calculate(page)
    await expect(page.getByRole('alert')).toContainText(e.text)
    await expect(page.getByRole('alert')).not.toContainText('object')
  })
}

test('calcul inconnu du serveur', async ({ page }) => {
  await open(page, {
    '/calculate-async': { job_id: 'a' },
    '/progress/a': (r: Route) => r.fulfill({ contentType: 'text/event-stream', body: 'event: error\ndata: {"error": "job not found"}\n\n' }),
  })
  await calculate(page)
  await expect(page.getByRole('alert')).toContainText('Calcul perdu')
})

test('un reglage change marque le resultat et l\'export', async ({ page }) => {
  await open(page, calcMocks(result()))
  await calculate(page)
  const stale = page.getByText('Réglages modifiés depuis ce calcul.')
  await expect(distance(page)).toBeVisible()
  await expect(stale).toHaveCount(0)

  // l'heure de depart ne change pas le calcul
  await page.getByLabel('Heure de départ').fill('09:00')
  await expect(stale).toHaveCount(0)

  const month = page.getByLabel('Mois prévu pour la course')
  await month.selectOption('1')
  await expect(stale).toBeVisible()
  const file = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Export GPX périmé' }).click()
  const gpx = readFileSync(await (await file).path(), 'utf8')
  expect(gpx).toContain('Réglages modifiés depuis ce calcul.')
  expect(gpx).toContain('<copyright author="Données : contributeurs d\'OpenStreetMap (ODbL)')
  await month.selectOption('7')
  await expect(stale).toHaveCount(0)

  await page.getByLabel('Acclimatation altitude').click()
  await expect(stale).toBeVisible()
  await page.getByLabel('Acclimatation altitude').click()
  await page.getByRole('radio', { name: 'Randonnée' }).click()
  await expect(stale).toBeVisible()
})

test('un point deplace marque le resultat', async ({ page }) => {
  await open(page, calcMocks(result()))
  await calculate(page)
  await expect(distance(page)).toBeVisible()
  // la carte se recadre sur la trace, on ramene la vue au marqueur de depart
  await page.evaluate(() => {
    const m = (window as unknown as { __map: { jumpTo(o: object): void } }).__map
    m.jumpTo({ center: [6.87, 45.88], zoom: 12, pitch: 0 })
  })
  await page.waitForTimeout(500)
  const box = (await page.locator('.maplibregl-marker').first().boundingBox())!
  await drag(page, box.x + box.width / 2, box.y + box.height / 2)
  await expect(page.getByText('Réglages modifiés depuis ce calcul.')).toBeVisible()
})

async function drag(page: Page, x: number, y: number) {
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x + 40, y + 30, { steps: 5 })
  await page.mouse.up()
}
