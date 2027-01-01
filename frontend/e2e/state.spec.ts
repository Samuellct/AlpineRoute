// ce que l'app retient : adresse, historique, suppressions ; et ce qu'elle redessine
import { test, expect } from '@playwright/test'
import type { Page, Route } from '@playwright/test'
import { calcMocks, calculate, detail, distance, feature, history, json, open, openSaved, openSettings, place, result } from './mocks'

const LINK = '/#start=45.87000,6.86000&end=45.89000,6.88000&activity=alpinism&month=9&time=04:30'
const field = (page: Page, name: string) => /^(Départ|Arrivée|Mois)$/.test(name) ? page.getByRole('combobox', { name, exact: true }) : page.getByLabel(name, { exact: true })
const jobs = (page: Page) => {
  const sent: string[] = []
  page.on('request', r => { if (r.method() === 'POST') sent.push(r.url()) })
  return sent
}

test('recharger rend la demande', async ({ page }) => {
  await open(page)
  await place(page)
  await field(page, 'Mois').selectOption('9')
  await field(page, 'Départ vers').fill('04:30')
  const more = async () => { await openSettings(page); await page.getByRole('button', { name: 'Plus de réglages' }).click() }
  await more()
  await field(page, "Acclimaté à l'altitude").uncheck()
  const before = await field(page, 'Départ').inputValue()
  await expect(page).toHaveURL(/#start=.*&end=.*&activity=alpinism&month=9&time=04:30&acclimatized=no$/)
  await page.reload()
  await expect(field(page, 'Départ')).toHaveValue(before)
  await expect(field(page, 'Arrivée')).not.toHaveValue('')
  await expect(field(page, 'Mois')).toHaveValue('9')
  await expect(field(page, 'Départ vers')).toHaveValue('04:30')
  await more()
  await expect(field(page, "Acclimaté à l'altitude")).not.toBeChecked()
  await page.getByRole('button', { name: 'Réinitialiser' }).click()
  await expect(page).toHaveURL(/\/$/)
})

for (const width of [1280, 390]) {
  test(`lien ouvert dans un autre navigateur, ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 })
    const sent = jobs(page)
    const asked: string[] = []
    page.on('request', r => asked.push(r.url()))
    await open(page, {}, { url: LINK, profile: null })
    await expect(field(page, 'Départ')).toHaveValue('45.87000, 6.86000')
    await expect(field(page, 'Mois')).toHaveValue('9')
    await expect(page.locator('.maplibregl-marker')).toHaveCount(2)
    await page.waitForTimeout(500)
    expect(sent).toEqual([])
    expect(asked.filter(u => u.includes('/api/') && u.includes('45.87'))).toEqual([])
    // aucun niveau accorde par l'adresse
    await expect(page.getByRole('radio', { name: 'Alpinisme' })).toHaveAttribute('aria-checked', 'true')
    await page.getByRole('button', { name: 'Calculer' }).click()
    await expect(page.getByRole('dialog', { name: 'Ton niveau en alpinisme' }).getByRole('button', { name: 'Calculer' })).toBeDisabled()
    await page.screenshot({ path: `test-results/link-${width}.png` })
  })
}

test('un itineraire enregistre rend ses points et son profil, pas celui du navigateur', async ({ page }) => {
  const profile = { activity: 'hiking' as const, max_grade: 4, glacier: false, climbing: true }
  const validity = { ...result().validity, profile }
  await open(page, history(detail({ validity }, { season_month: 9 })))
  await openSaved(page)
  await openSettings(page)
  await expect(page.getByRole('radio', { name: /^T4/ })).toBeChecked()
  await page.keyboard.press('Escape')
  await expect(page.getByText('Réglages modifiés depuis ce calcul.')).toHaveCount(0)
  await page.getByRole('button', { name: 'Modifier le trajet' }).click()
  await expect(field(page, 'Départ')).toHaveValue('45.74781, 7.01140')
  await expect(field(page, 'Mois')).toHaveValue('9')
  await page.getByRole('radio', { name: 'Alpinisme' }).click()
  await page.getByRole('button', { name: 'Revenir au résultat' }).click()
  await expect(page.getByText('Réglages modifiés depuis ce calcul.')).toBeVisible()
})

// ---- suppressions ----

const ZONE = { id: 4, created_at: '', name: 'Séracs du Géant', zone_type: 'serac', cost_multiplier: 50, active: 1,
  geojson: { type: 'Polygon', coordinates: [[[6.86, 45.87], [6.88, 45.87], [6.88, 45.89], [6.86, 45.87]]] } }

function deletable(calls: string[]) {
  const gone = (r: Route, id: number) => { calls.push(`${r.request().method()} ${id}`); return json(r, { status: 'deleted', id }) }
  return {
    ...history(), '/zones': { zones: [ZONE], count: 1 }, '/zones/4': (r: Route) => gone(r, 4),
    '/routes/1': (r: Route) => (r.request().method() === 'DELETE' ? gone(r, 1) : json(r, detail())),
    '/jobs': (r: Route) => { calls.push('POST job'); return json(r, { job_id: 'a' }, 202) },
    '/jobs/a/events': calcMocks(result())['/jobs/a/events'],
  }
}

for (const width of [1280, 390]) {
  test(`supprimer puis retablir, ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 })
    const calls: string[] = []
    await open(page, deletable(calls))
    await openSettings(page)
    await page.getByRole('button', { name: 'Supprimer Séracs du Géant' }).click()
    await expect(page.getByText('Aucune zone')).toBeVisible()
    await page.getByRole('button', { name: 'Rétablir' }).click()
    await expect(page.getByRole('button', { name: 'Supprimer Séracs du Géant' })).toBeVisible()
    await page.keyboard.press('Escape')

    await page.getByRole('button', { name: 'Historique' }).click()
    await page.getByRole('button', { name: 'Supprimer 45.748, 7.011' }).click()
    await expect(page.getByText('Aucun itinéraire enregistré')).toBeVisible()
    await page.screenshot({ path: `test-results/undo-${width}.png` })
    await page.getByRole('button', { name: 'Rétablir' }).click()
    await expect(page.getByText('45.748, 7.011')).toBeVisible()
    await page.waitForTimeout(8500)
    expect(calls).toEqual([])
    await page.getByRole('button', { name: 'Supprimer 45.748, 7.011' }).click()
    await expect.poll(() => calls, { timeout: 12_000 }).toEqual(['DELETE 1'])
    await expect(page.getByRole('button', { name: 'Rétablir' })).toHaveCount(0)
  })
}

test('une zone supprimee l\'est avant le calcul', async ({ page }) => {
  const calls: string[] = []
  await open(page, deletable(calls))
  await openSettings(page)
  await page.getByRole('button', { name: 'Supprimer Séracs du Géant' }).click()
  await page.keyboard.press('Escape')
  await calculate(page)
  await expect(distance(page)).toBeVisible()
  expect(calls).toEqual(['DELETE 4', 'POST job'])
})

test('fermer la page envoie la suppression', async ({ page }) => {
  const calls: string[] = []
  await open(page, deletable(calls))
  await openSettings(page)
  await page.getByRole('button', { name: 'Supprimer Séracs du Géant' }).click()
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pagehide')))
  await expect.poll(() => calls).toEqual(['DELETE 4'])
})

// ---- rendus ----

interface Fiber { child: Fiber | null; sibling: Fiber | null; alternate: Fiber | null; flags: number; type: unknown }

test('40 survols du profil ne redessinent que le profil', async ({ page }) => {
  // le crochet des outils react : chaque rendu y passe
  await page.addInitScript(() => {
    const counts: Record<string, number> = {}
    const walk = (next: Fiber, prev: Fiber | null) => {
      const name = typeof next.type === 'function' ? next.type.name : ''
      if (name && prev && next.flags & 1) counts[name] = (counts[name] ?? 0) + 1
      if (prev && next.child === prev.child) return
      for (let c = next.child; c; c = c.sibling) walk(c, c.alternate)
    }
    Object.assign(window, { __renders: counts, __REACT_DEVTOOLS_GLOBAL_HOOK__: {
      supportsFiber: true, renderers: new Map(), inject: () => 1, onCommitFiberUnmount() {}, onPostCommitFiberRoot() {},
      onCommitFiberRoot: (_: number, root: { current: Fiber }) => walk(root.current, root.current.alternate),
    } })
  })
  const line = Array.from({ length: 2000 }, (_, i) => [6.86 + i * 1e-5, 45.875 + i * 5e-6, 2000 + 200 * Math.sin(i / 100)])
  await open(page, calcMocks(result({}, { route: { ...feature(), geometry: { type: 'LineString', coordinates: line } } })))
  await calculate(page)
  await expect(page.locator('.recharts-surface').first()).toBeVisible()
  await page.waitForTimeout(1500)
  const box = (await page.locator('.recharts-wrapper').boundingBox())!
  const renders = () => page.evaluate(() => (window as unknown as { __renders: Record<string, number> }).__renders)
  const before = await renders()
  for (let i = 0; i < 40; i++) {
    await page.mouse.move(box.x + 100 + i * 20, box.y + box.height / 2)
    await page.waitForTimeout(40)
  }
  const after = await renders()
  await expect(page.locator('.maplibregl-marker')).toHaveCount(3)
  const more = (name: string) => (after[name] ?? 0) - (before[name] ?? 0)
  console.log('rendus pour 40 survols', ['ElevationProfile', 'RouteMap', 'Result', 'Alerts', 'PassageLine', 'Layout'].map(n => `${n} ${more(n)}`).join(', '))
  expect(before.Layout).toBeGreaterThan(0)
  expect(more('ElevationProfile')).toBeGreaterThan(20)
  for (const n of ['RouteMap', 'Result', 'Alerts', 'PassageLine', 'Layout']) expect(more(n)).toBe(0)
})
