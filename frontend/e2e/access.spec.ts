// accessibilite : axe-core sur chaque ecran, tout au clavier, cibles et textes assez grands au telephone
import { AxeBuilder } from '@axe-core/playwright'
import { test, expect } from '@playwright/test'
import type { Page } from '@playwright/test'
import { calcMocks, feature, open, openAside, openLayers, openSettings, part, passage, place, result, sheet } from './mocks'

const main = feature({
  rank: 1, avalanche_bulletin: 'https://meteofrance.com/meteo-montagne', segments: [part(0, 2), part(2, 3.72, { kind: 'offtrail', source: 'computed', grade: null, glacier: true, snow_likely: true })],
  steep_passages: [{ from_km: 2.2, to_km: 2.3, length_m: 100, max_deg: 52, on_trail: false, very_steep: [] }],
  duration: { activity: 'hiking', moving_h: 1, p25_h: 1.2, p50_h: 1.5, p75_h: 2, p90_h: 3 }, daylight: { month: 7, sunrise_h: 6, sunset_h: 21 },
})
const rich = result({}, { warnings: [{ code: 'protected_unknown', message: 'Espaces protégés inconnus sur 2,0 km du tracé.' }], n_routes: 2, route: main, routes: [main, feature({ rank: 2, distance_km: 4.1 })] })
const ZONE = { id: 4, created_at: '', name: 'Couloir', zone_type: 'rockfall', cost_multiplier: 50, active: 1,
  geojson: { type: 'Polygon', coordinates: [[[6.86, 45.87], [6.88, 45.87], [6.88, 45.89], [6.86, 45.87]]] } }

async function check(page: Page, screen: string) {
  await page.waitForTimeout(350)   // transitions finies, sinon les couleurs mesurees sont intermediaires
  const { violations } = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa']).analyze()
  expect(violations.map(v => `${screen} : ${v.id} (${v.impact}) ${v.nodes.map(n => n.target).join(' ; ')}`)).toEqual([])
}

// cibles d'au moins 24 px partout, 44 px pour les commandes du telephone ; textes de 12 px au moins
async function sizes(page: Page, screen: string) {
  const bad = await page.evaluate(() => {
    const out: string[] = []
    const seen = (e: Element) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && getComputedStyle(e).visibility !== 'hidden' }
    for (const e of Array.from(document.querySelectorAll('.app button, .app select, .app summary, .app input:not([type=radio], [type=checkbox]), dialog button'))) {
      if (!seen(e) || e.closest('.credit') || e.classList.contains('link') || e.classList.contains('grab')) continue
      const r = e.getBoundingClientRect()
      if (r.height < 43.5) out.push(`${e.textContent || e.getAttribute('aria-label')} ${Math.round(r.height)} px`)
    }
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      const e = n.parentElement!
      if (!n.textContent!.trim() || !seen(e) || e.closest('script, style, [aria-hidden=true], .maplibregl-map')) continue
      if (parseFloat(getComputedStyle(e).fontSize) < 12) out.push(`texte ${n.textContent} ${getComputedStyle(e).fontSize}`)
    }
    return out
  })
  expect(bad.map(b => `${screen} : ${b}`)).toEqual([])
}

for (const width of [1280, 390]) {
  test(`axe-core sans violation, ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 })
    await open(page, { ...calcMocks(rich), '/zones': { zones: [ZONE], count: 1 } }, { consent: false })
    const look = async (screen: string) => { await check(page, screen); if (width < 760) await sizes(page, screen) }
    await look('saisie vide')
    await place(page)
    await page.getByRole('button', { name: 'Calculer' }).click()
    await look('niveau')
    await page.getByRole('dialog').getByRole('button', { name: 'Calculer' }).click()
    await passage(page, 'Passage clé').click()
    await openAside(page)
    await look('fiche')
    await openSettings(page)
    await page.getByRole('button', { name: 'Plus de réglages' }).click()
    await look('reglages')
    await page.keyboard.press('Escape')
    await openLayers(page)
    await look('calques')
    await page.keyboard.press('Escape')
    await page.getByRole('button', { name: 'Sources' }).click()
    await look('sources')
  })
}

test('un calcul complet au clavier', async ({ page }) => {
  await open(page, {
    ...calcMocks(rich),
    '/geocode': { results: [{ display_name: 'Montenvers, Chamonix', lat: '45.93', lon: '6.91' }, { display_name: 'Signal Forbes, Chamonix', lat: '45.92', lon: '6.91' }] },
  })
  const tabTo = async (name: string, role: 'button' | 'combobox' | 'radio' = 'button', target = page.getByRole(role, { name })) => {
    for (let i = 0; i < 40 && !(await target.evaluate(e => e === document.activeElement)); i++) await page.keyboard.press('Tab')
    await expect(target).toBeFocused()
  }
  for (const [field, downs, name] of [['Départ', 1, 'Montenvers'], ['Arrivée', 2, 'Signal Forbes']] as const) {
    await tabTo(field, 'combobox')
    await page.keyboard.type(field === 'Départ' ? 'Montenvers' : 'Forbes')
    await page.keyboard.press('Enter')
    await expect(page.getByRole('option', { name })).toBeVisible()
    for (let i = 0; i < downs; i++) await page.keyboard.press('ArrowDown')
    await page.keyboard.press('Enter')
    await expect(page.getByRole('combobox', { name: field })).toHaveValue(name)
  }
  await tabTo('Alpinisme', 'radio')
  await page.keyboard.press('ArrowLeft')
  await expect(page.getByRole('radio', { name: 'Randonnée' })).toBeFocused()
  await expect(page.getByRole('radio', { name: 'Randonnée' })).toHaveAttribute('aria-checked', 'true')
  await tabTo('Réglages')
  await page.keyboard.press('Enter')
  await expect(page.getByRole('complementary', { name: 'Réglages' })).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('button', { name: 'Réglages' })).toBeFocused()
  await tabTo('Calculer')
  await page.keyboard.press('Enter')
  await expect(sheet(page)).toBeVisible()
  // le focus suit, de la saisie a la fiche et retour
  const edit = page.getByRole('button', { name: 'Modifier le trajet' }), back = page.getByRole('button', { name: 'Revenir au résultat' })
  await expect(edit).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(back).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(edit).toBeFocused()
  await tabTo('', 'button', passage(page, /^Hors sentier (Sur glacier )?\d/))
  await page.keyboard.press('Enter')
  await expect(page.getByRole('button', { name: 'Éviter ce passage' })).toBeVisible()
  await tabTo('Exporter')
})

test('marqueurs nommes', async ({ page }) => {
  await open(page)
  await place(page)
  for (const name of ['Départ', 'Arrivée']) await expect(page.getByRole('img', { name })).toBeVisible()
})
