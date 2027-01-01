// suivi du calcul : un seul a la fois, coupures, erreurs, resultat perime
import { test, expect } from '@playwright/test'
import type { Page, Route } from '@playwright/test'
import { calcMocks, calculate, distance, done, gpxFile, history, json, open, openSaved, openSettings, result, sse } from './mocks'

const wait = (ms: number) => new Promise(r => setTimeout(r, ms))

// deux calculs de suite : a finit apres 4 s, b tout de suite
function race() {
  let n = 0
  const late = (ms: number, km: number) => async (r: Route) => {
    await wait(ms)
    await sse(r, done(result({ distance_km: km }))).catch(() => {}) // requete deja abandonnee
  }
  return {
    '/jobs': (r: Route) => json(r, { job_id: ++n === 1 ? 'a' : 'b' }),
    '/jobs/a/events': late(4000, 99.99), '/jobs/b/events': late(100, 22.22),
    ...history(),
  }
}

test('un calcul abandonne par Annuler ne revient pas', async ({ page }) => {
  await open(page, race())
  await calculate(page)
  await expect(page.getByRole('progressbar', { name: 'Calcul en cours' })).toBeVisible()
  await page.waitForTimeout(300)
  await page.getByRole('button', { name: 'Annuler' }).click()
  await page.waitForTimeout(4500)
  await expect(distance(page)).toHaveCount(0)
})

test('un ancien calcul ne remplace pas le nouveau', async ({ page }) => {
  await open(page, race())
  await calculate(page)
  await page.waitForTimeout(300)
  await openSaved(page)
  await page.getByRole('button', { name: 'Modifier le trajet' }).click()
  await page.getByRole('button', { name: 'Calculer' }).click()
  await expect(distance(page)).toContainText('22,2')
  await page.waitForTimeout(4500)
  await expect(distance(page)).toContainText('22,2')
})

test('ouvrir l\'historique n\'arrete pas le suivi', async ({ page }) => {
  await open(page, race())
  await calculate(page)
  await page.getByRole('button', { name: 'Historique' }).click()
  await page.waitForTimeout(4500)
  await expect(distance(page)).toContainText('100,0')
})

test('une coupure de 10 s ne perd pas le calcul', async ({ page }) => {
  let t0 = 0
  await open(page, {
    '/jobs': { job_id: 'a' },
    '/jobs/a/events': (r: Route) => {
      t0 ||= Date.now()
      return Date.now() - t0 < 10_000 ? r.abort('internetdisconnected') : sse(r, done(result({ distance_km: 12.34 })))
    },
  })
  await calculate(page)
  await expect(distance(page)).toContainText('12,3', { timeout: 25_000 })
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
    await open(page, { '/jobs': e.answer })
    await calculate(page)
    await expect(page.getByRole('alert')).toContainText(e.text)
    await expect(page.getByRole('alert')).not.toContainText('object')
  })
}

test('calcul inconnu du serveur', async ({ page }) => {
  await open(page, {
    '/jobs': { job_id: 'a' },
    '/jobs/a/events': (r: Route) => r.fulfill({ contentType: 'text/event-stream', body: 'event: error\ndata: {"code": "job_not_found", "detail": "x"}\n\n' }),
  })
  await calculate(page)
  await expect(page.getByRole('alert')).toContainText('Calcul perdu')
})

test('un reglage change marque le resultat et l\'export', async ({ page }) => {
  const sent: { stale: boolean }[] = []
  await open(page, { ...calcMocks(result()), '/export/gpx': gpxFile(sent) })
  await calculate(page)
  const stale = page.getByText('Réglages modifiés depuis ce calcul.')
  await expect(distance(page)).toBeVisible()
  await expect(stale).toHaveCount(0)

  // l'heure de depart ne change pas le calcul
  const edit = () => page.getByRole('button', { name: 'Modifier le trajet' }).click()
  const back = () => page.getByRole('button', { name: 'Revenir au résultat' }).click()
  await edit()
  await page.getByLabel('Départ vers').fill('09:00')
  await back()
  await expect(stale).toHaveCount(0)

  await edit()
  await page.getByLabel('Mois').selectOption('1')
  await back()
  await expect(stale).toBeVisible()
  await expect(page.getByRole('button', { name: 'Recalculer' })).toBeVisible()
  const file = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Exporter quand même' }).click()
  await file
  expect(sent[0].stale).toBe(true)
  await edit()
  await page.getByLabel('Mois').selectOption('7')
  await back()
  await expect(stale).toHaveCount(0)

  await openSettings(page)
  await page.getByRole('button', { name: 'Plus de réglages' }).click()
  await page.getByLabel("Acclimaté à l'altitude").click()
  await expect(stale).toBeVisible()
  await page.getByLabel("Acclimaté à l'altitude").click()
  await expect(stale).toHaveCount(0)
  await page.getByRole('radio', { name: /^T3/ }).check()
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
