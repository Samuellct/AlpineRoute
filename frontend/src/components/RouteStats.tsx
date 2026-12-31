import type { ReactNode } from 'react'
import { useStale } from '../state/actions'
import { useCalc, useDisplay, useRequest } from '../state/context'
import { selectedIndex } from '../state/display'
import { departureOf } from '../state/request'
import { t, tCode, type TextKey } from '../i18n'
import { warningsOf } from '../warnings'
import { formatDuration, formatHour, latestDeparture } from '../sun'
import { getSelectedRoute } from '../types'
import type { RouteFeature, ShownResult, SteepPassage } from '../types'

const STRATEGIES: Record<string, { name: TextKey; color: string }> = {
  network: { name: 'strategy.network', color: 'bg-green-600' },
  hybrid: { name: 'strategy.hybrid', color: 'bg-blue-600' },
  raster: { name: 'strategy.raster', color: 'bg-amber-600' },
  gpx_hybrid: { name: 'strategy.gpx', color: 'bg-blue-600' },
  gpx_trail_hybrid: { name: 'strategy.gpx', color: 'bg-blue-600' },
  hybrid_bridge: { name: 'strategy.bridge', color: 'bg-blue-500' },
}

const formatKm = (km: number) => km.toFixed(1).replace('.', ',')

const highest = (s: SteepPassage) => Math.max(0, ...(s.heights_m ?? []).map(h => h ?? 0))

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="mt-2 text-sm">
      <h4 className="text-gray-400">{title}</h4>
      <ul className="max-h-36 overflow-y-auto pr-1">{children}</ul>
    </section>
  )
}

// ecart de duree mediane avec le premier de la liste
function gap(route: RouteFeature, first: RouteFeature): string {
  const a = route.properties.duration?.p50_h, b = first.properties.duration?.p50_h
  if (a == null || b == null) return ''
  const text = formatDuration(Math.abs(a - b))
  return text === '0 min' ? t('results.sameDuration') : `${a > b ? '+' : '−'} ${text}`
}

function RouteList({ routes, result }: { routes: RouteFeature[]; result: ShownResult }) {
  const [display, setDisplay] = useDisplay()
  return (
    <ul className="mb-2 flex flex-col gap-1">
      {routes.map((r, i) => {
        const p = r.properties
        const on = i === selectedIndex(display, result)
        return (
          <li key={i}>
            <button
              type="button"
              aria-pressed={on}
              onClick={() => setDisplay({ selected: { of: result, index: i } })}
              className={`flex w-full items-baseline justify-between gap-3 rounded px-2 py-1.5 text-left text-sm cursor-pointer ${on ? 'bg-gray-700 font-medium' : 'bg-gray-800 hover:bg-gray-700'}`}
            >
              <span>
                {p.variant_name ?? t('results.route', { n: i + 1 })}
                {!!p.out_of_profile?.length && <span className="ml-2 text-xs text-red-300">{t('results.outOfProfile')}</span>}
              </span>
              <span className="shrink-0">{i === 0 ? (p.duration ? formatDuration(p.duration.p50_h) : '') : gap(r, routes[0])}</span>
            </button>
          </li>
        )
      })}
    </ul>
  )
}

export default function RouteStats() {
  const [request] = useRequest()
  const [{ result }] = useCalc()
  const [display] = useDisplay()
  const stale = useStale()
  if (!result) return null

  const route = getSelectedRoute(result, selectedIndex(display, result))
  if (!route) return null

  const p = route.properties
  const ct = result.computation_time_s
  const routes = result.routes ?? []

  const d = p.duration
  const latest = latestDeparture(p)

  const stats: { label: string; value: string; late?: boolean }[] = [
    { label: t('results.distance'), value: `${p.distance_km} km` },
    { label: t('results.climb'), value: `${p.dplus_m} m` },
    { label: t('results.descent'), value: `${p.dminus_m} m` },
    ...(p.glacier_pct == null ? [] : [{ label: t('results.glacier'), value: `${p.glacier_pct} %` }]),
    ...(p.resolution_m == null ? [] : [{ label: t('results.resolution'), value: `${p.resolution_m} m` }]),
    { label: t('results.calc'), value: `${ct} s` },
  ]

  // sur une ligne entiere, la fourchette ne tient pas dans une demi-colonne
  const timing: typeof stats = d ? [
    { label: t('results.duration'), value: t('results.range', { from: formatDuration(d.p25_h), to: formatDuration(d.p75_h) }) },
    { label: t('results.durationCareful'), value: formatDuration(d.p90_h) },
    ...(latest === null ? [] : [{
      label: t('results.beforeNight'),
      value: latest < 0 ? t('results.overADay') : t('results.leaveBefore', { hour: formatHour(latest) }),
      late: departureOf(request) > latest,
    }]),
  ] : [] // enregistre avant la fourchette de duree

  const strategyKey = p.variant_name ? 'gpx_hybrid' : result.strategy
  const strategyInfo = strategyKey ? STRATEGIES[strategyKey] : null
  const reasons = p.out_of_profile ?? []
  const steep = (p.steep_passages ?? []).filter(s => s.length_m > 0)
  // le total des passages raides ferait double emploi avec leur liste
  const warnings = warningsOf(result, route).filter(w => w.code !== 'steep_passages' || steep.length === 0)

  return (
    <div>
      <h3 className="text-xs text-gray-400 mb-2 uppercase tracking-wider">
        {t('results.title')}
      </h3>

      {routes.length > 1 && <RouteList routes={routes} result={result} />}

      {stale && (
        <div role="status" className="bg-amber-50 border border-amber-300 text-amber-800 text-xs p-2 rounded mb-2">{t('results.stale')}</div>
      )}

      <div className={stale ? 'opacity-60' : ''}>
      {/* strategie */}
      {strategyInfo && (
        <div className="flex items-center gap-2 mb-2">
          <span className={`text-xs px-2 py-0.5 rounded ${strategyInfo.color} text-white`}>
            {t(strategyInfo.name)}
          </span>
        </div>
      )}

      {/* layers */}
      {result.layers_used && result.layers_used.length > 0 && (
        <div className="flex flex-wrap gap-1 mb-2">
          {[...new Set(result.layers_used.map(l => tCode('layers', l) ?? l))].map(l => (
            <span key={l} className="text-[10px] px-1.5 py-0.5 rounded bg-gray-700 text-gray-300">
              {l}
            </span>
          ))}
        </div>
      )}

      {/* valhalla dispo */}
      {result.valhalla_available === false && (
        <div className="text-[10px] text-gray-400 mb-1">
          {t('results.networkMissing')}
        </div>
      )}

      <div className="flex flex-col gap-y-1 text-sm mb-1">
        {timing.map(s => (
          <div key={s.label} className="flex justify-between">
            <span className="text-gray-400">{s.label}</span>
            <span className={`font-medium ${s.late ? 'text-amber-400' : ''}`}>{s.value}</span>
          </div>
        ))}
      </div>
      <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm">
        {stats.map(s => (
          <div key={s.label} className="flex justify-between">
            <span className="text-gray-400">{s.label}</span>
            <span className="font-medium">{s.value}</span>
          </div>
        ))}
      </div>

      {reasons.length > 0 && (
        <Section title={t('results.outOfProfileTitle')}>
          {reasons.map(r => (
            <li key={r.reason} className="flex justify-between gap-3">
              <span>{tCode('reasons', r.reason) ?? r.reason}</span>
              <span className="shrink-0">{r.km < 0.1 ? `${Math.round(r.km * 1000)} m` : `${formatKm(r.km)} km`}</span>
            </li>
          ))}
        </Section>
      )}

      {steep.length > 0 && (
        <Section title={t('legend.steep')}>
          {steep.map(s => (
            <li key={s.from_km} className="grid grid-cols-[4rem_3.5rem_2.5rem_1fr]">
              <span>{`km ${formatKm(s.from_km)}`}</span>
              <span className="text-right">{`${s.length_m} m`}</span>
              <span className="text-right font-medium">{`${s.max_deg}°`}</span>
              {/* ressaut de plus de 55 deg : le plus haut du passage */}
              {!!highest(s) && <span className="text-right">{t('results.height', { m: highest(s) })}</span>}
            </li>
          ))}
        </Section>
      )}
      </div>

      {warnings.map((w) => (
        <div key={w.code} className="bg-amber-50 border border-amber-300 text-amber-800 text-xs p-2 rounded mt-2">
          {w.message}
        </div>
      ))}
    </div>
  )
}
