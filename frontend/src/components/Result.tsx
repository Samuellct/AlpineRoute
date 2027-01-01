// la fiche : colonne en equerre avec le profil sur bureau, feuille du bas au telephone
import { lazy, Suspense, useMemo, useRef, useState, type PointerEvent, type ReactNode } from 'react'
import { back, caret, chart, edit, end, exported, gear, start } from '../design/icons.json'
import { marker } from '../design/lines.gen.json'
import { errorText } from '../api'
import { takeFocus } from '../focus'
import { useExport } from '../hooks/useExport'
import { formatDate, formatKm, formatMeters } from '../format'
import { passageColor, passageName, stepName } from '../passageText'
import { t } from '../i18n'
import '../i18nMore'
import { corridor } from '../corridor'
import { hardest, hoursAt, passagesOf, type Passage } from '../passages'
import { placeText } from '../place'
import { useActions, useStale } from '../state/actions'
import { useCalc, useDisplay, useRequest } from '../state/context'
import { avoidedOf, hasProfile, pickedPassage, profileShown, selectedIndex, toggled } from '../state/display'
import { departureOf } from '../state/request'
import { hot } from '../state/store'
import { stepsOf } from '../steps'
import { formatDuration, formatHour } from '../sun'
import type { RouteFeature, ShownResult, ZoneCreate } from '../types'
import Alerts from './Alerts'
import ErrorBoundary from './ErrorBoundary'
import Icon from './Icon'
import PassageLine, { Group } from './PassageLine'

const ElevationProfile = lazy(() => import('./ElevationProfile'))

// fiches de l'office de haute montagne de Chamonix
const CONDITIONS_URL = 'https://www.chamoniarde.com/montagne/cahier-de-courses'

function Figures({ route }: { route: RouteFeature }) {
  const p = route.properties, d = p.duration
  return (
    <dl className="figures">
      {d && <div><dt>{t('results.duration')}</dt><dd>{t('results.range', { from: formatDuration(d.p25_h), to: formatDuration(d.p75_h) })}</dd></div>}
      <div><dt>{t('results.distance')}</dt><dd>{formatKm(p.distance_km)}</dd></div>
      <div><dt>{t('results.climb')}</dt><dd>{p.dplus_m} m</dd></div>
    </dl>
  )
}

// ecart de duree avec celui qu'on regarde
function gap(route: RouteFeature, shown: RouteFeature): string {
  const a = route.properties.duration?.p50_h, b = shown.properties.duration?.p50_h
  if (a == null || b == null) return ''
  const text = formatDuration(Math.abs(a - b))
  return text === '0 min' ? t('results.sameDuration') : `${a > b ? '+' : '−'} ${text}`
}

function Others({ result, index }: { result: ShownResult; index: number }) {
  const [, setDisplay] = useDisplay()
  const routes = result.routes ?? []
  if (routes.length < 2) return null
  return (
    <div className="block">
      <h2 className="sub">{t('results.others')}</h2>
      <ul>
        {routes.map((r, i) => i !== index && (
          <li key={i}>
            <button type="button" className="line" onClick={() => { hot.set(null); setDisplay({ selected: { of: result, index: i }, passage: null }) }}
              onPointerEnter={() => hot.set(r)} onPointerLeave={() => hot.set(null)} onFocus={() => hot.set(r)} onBlur={() => hot.set(null)}>
              <span className="grow">
                {r.properties.variant_name ?? (i === 0 ? t('results.first') : t('results.variant', { n: i }))}
                {!!r.properties.out_of_profile?.length && <span className="small block-text">{t('results.outOfProfile')}</span>}
              </span>
              <span className="len">{formatKm(r.properties.distance_km)}</span>
              <span className="hour gap-time">{gap(r, routes[index])}</span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  )
}

function Foundations({ result, route, geojson }: { result: ShownResult; route: RouteFeature; geojson: (() => void) | null }) {
  const p = route.properties, v = p.validity ?? result.validity
  const rows: [string, string][] = [
    ...(p.duration ? [[t('results.durationCareful'), formatDuration(p.duration.p90_h)] as [string, string]] : []),
    [t('results.descent'), `${p.dminus_m} m`],
    ...(p.resolution_m ? [[t('results.relief'), formatMeters(p.resolution_m)] as [string, string]] : []),
    ...(v?.osm_date ? [[t('results.trailsDate'), formatDate(v.osm_date)] as [string, string]] : []),
    [t('results.calc'), `${Math.round(result.computation_time_s)} s`],
  ]
  return (
    <details className="calc">
      <summary>{t('results.details')}<Icon icon={caret} size={12} className="turn" /></summary>
      <dl>{rows.map(([k, x]) => <div key={k} className="contents"><dt>{k}</dt><dd>{x}</dd></div>)}</dl>
      {geojson && <button type="button" className="link" onClick={geojson}>{t('export.geojson')}</button>}
    </details>
  )
}

function Always({ result, route, geojson }: { result: ShownResult; route: RouteFeature; geojson: (() => void) | null }) {
  const date = (route.properties.validity ?? result.validity)?.osm_date
  return (
    <div className="block">
      <p className="always">
        {date && <>{t('always.trails', { date: formatDate(date) })} </>}
        <a className="link" href={CONDITIONS_URL} target="_blank" rel="noreferrer">{t('always.conditions')}</a>{'. '}
        {t('always.rescue')} <a className="link" href="tel:112">112</a>
      </p>
      <Foundations result={result} route={route} geojson={geojson} />
    </div>
  )
}

export default function Result({ narrow }: { narrow: boolean }) {
  const [request] = useRequest()
  const [{ result }] = useCalc()
  const [display, setDisplay] = useDisplay()
  const actions = useActions()
  const stale = useStale()
  const [failed, setFailed] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const drag = useRef<number | null>(null)
  const index = selectedIndex(display, result)
  const route = (result!.routes?.[index] ?? result!.route)!
  const save = useExport(result!, route, stale)

  const passages = useMemo(() => passagesOf(route.properties), [route])
  const top = useMemo(() => hardest(passages), [passages])
  const steps = useMemo(() => stepsOf(passages), [passages])
  const hours = useMemo(() => hoursAt(route.properties), [route])
  const departure = departureOf(request)
  const picked = pickedPassage(display, route), avoided = avoidedOf(display, route)
  const shown = profileShown(display, result)
  const pick = (i: number) => setDisplay({ passage: picked === i ? null : { of: route, index: i }, sheet: display.sheet || 1 })

  const line = (i: number, more: { icon?: boolean; name?: string; small?: ReactNode; lean?: boolean; bar?: string } = {}) => (
    <PassageLine key={i} passage={passages[i]} hour={hours && departure + hours(passages[i].from)} open={picked === i} avoided={avoided.includes(i)}
      canAvoid={!!corridor(route, passages[i])} onToggle={() => pick(i)}
      onAvoid={() => setDisplay({ avoided: { of: route, list: toggled(avoided, i) } })} {...more} />
  )

  async function recalculate() {
    setFailed(null)
    setBusy(true)
    const zones = avoided.flatMap((i): ZoneCreate[] => {
      const p = passages[i], area = corridor(route, p)
      return area ? [{ name: t('passage.zoneName', { name: passageName(p), km: p.from.toFixed(1).replace('.', ',') }), zone_type: 'forbidden',
        cost_multiplier: 100, geojson: area as unknown as Record<string, unknown>, active: true }] : []
    })
    try {
      await actions.avoidAndCalculate(zones)
    } catch (e) {
      setFailed(errorText(e))
    }
    setBusy(false)
  }

  const names = <>
    <Icon icon={start} size={12} color={marker.start} /><span className="cut-text">{placeText(request.start)}</span>
    <Icon icon={end} size={12} color={marker.end} /><span className="cut-text">{placeText(request.end)}</span>
  </>
  const gearButton = (
    <button type="button" className="icon-btn" aria-label={t('settings.title')} aria-expanded={display.panel === 'settings'} onClick={actions.openSettings}><Icon icon={gear} size={19} /></button>
  )
  const body: ReactNode = <>
    {(stale || failed || save.error) && (
      <div className="block">
        {stale && (
          <div role="status" className="notice">{t('results.stale')} <button type="button" className="link" onClick={save.gpx}>{t('export.gpxStale')}</button></div>
        )}
        {(failed ?? save.error) && <div role="alert" className="error">{failed ?? save.error}</div>}
      </div>
    )}
    <Alerts key={index} result={result!} route={route} departure={departure} passages={passages} top={top} picked={picked} line={line}
      onPick={(p: Passage) => setDisplay({ passage: { of: route, index: passages.indexOf(p) }, sheet: display.sheet || 1 })} />
    {passages.length > 0 && (
      <div className="block">
        <h2 className="sub">{t('passage.title')}</h2>
        <ul className="steps" key={index} aria-label={t('passage.title')}>
          {steps.map((s, n) => {
            const name = stepName(s, passages), colors = s.of.filter(i => passages[i].kind === s.kind).map(i => passageColor(passages[i]))
            const small = s.ice ? t('passage.onIce') : undefined
            // en tirets comme dans le profil : un trait plein se lirait comme un sentier
            const bar = s.kind === 'offtrail' ? `repeating-linear-gradient(${colors[0]} 0 6px, transparent 6px 10px)` : colors.length > 1 ? `linear-gradient(${colors.join(', ')})` : colors[0], first = passages[s.of[0]]
            return s.of.length === 1 ? line(s.of[0], { name, bar, small }) : (
              <Group key={`s${n}`} text={name} small={small} bar={bar} inside={picked !== null && s.of.includes(picked)}
                side={<><span className="len">{formatMeters(s.meters)}</span>{hours && <span className="hour">{formatHour(departure + hours(first.from))}</span>}</>}>
                <ul>{s.of.map(i => line(i))}</ul>
              </Group>
            )
          })}
        </ul>
      </div>
    )}
    <Others result={result!} index={index} />
    <Always result={result!} route={route} geojson={save.geojson} />
  </>
  const foot = (
    <div className="foot row">
      {stale || avoided.length > 0
        ? <button type="button" className="btn go" disabled={busy} onClick={recalculate}>{t('calc.again')}</button>
        : <button type="button" className="btn go" disabled={save.busy} onClick={save.gpx}><Icon icon={exported} size={16} />{t('export.gpx')}</button>}
      <span className="grow" />
      {hasProfile(route) && (
        <button type="button" className="btn" aria-expanded={shown} onClick={() => setDisplay({ profileHidden: !display.profileHidden })}>
          <Icon icon={chart} />{t('profile.title')}<Icon icon={caret} size={14} className="turn" />
        </button>
      )}
    </div>
  )
  const profile = <ErrorBoundary resetKey={route}><Suspense><ElevationProfile route={route} passages={passages} picked={picked} avoided={avoided} /></Suspense></ErrorBoundary>

  if (!narrow) return (
    <div className="square">
      <section className="col" aria-label={t('results.title')}>
        <div className="head">
          <div className="row"><Icon icon={start} size={12} color={marker.start} /><h1 className="grow cut-text">{placeText(request.start)}</h1>
            <button ref={takeFocus} type="button" className="icon-btn" aria-label={t('trip.edit')} onClick={actions.edit}><Icon icon={edit} /></button></div>
          <div className="row"><Icon icon={end} size={12} color={marker.end} /><span className="grow cut-text">{placeText(request.end)}</span>{gearButton}</div>
        </div>
        <Figures route={route} />
        <div key={index} className="scroll" tabIndex={0} role="group" aria-label={t('results.list')}>{body}</div>
        {foot}
      </section>
      {/* masque, le bras garde sa place pour se replier */}
      <section className="arm" aria-label={t('profile.label')}><div className="arm-in">{profile}</div></section>
    </div>
  )

  const sheetTo = (to: number) => setDisplay({ sheet: Math.max(0, Math.min(2, to)) as 0 | 1 | 2 })
  const release = (e: PointerEvent) => {
    const from = drag.current
    drag.current = null
    if (from === null) return
    const moved = e.clientY - from
    sheetTo(Math.abs(moved) < 12 ? (display.sheet + 1) % 3 : display.sheet + (moved < 0 ? 1 : -1))
  }
  return <>
    <header className="topbar surface">
      <button ref={takeFocus} type="button" className="icon-btn" aria-label={t('trip.edit')} onClick={actions.edit}><Icon icon={back} size={17} /></button>
      <h1 className="grow">{names}</h1>{gearButton}
    </header>
    <section className="sheet" aria-label={t('results.title')}>
      <button type="button" className="grab" aria-label={t(display.sheet === 2 ? 'sheet.lower' : 'sheet.raise')} aria-expanded={display.sheet > 0}
        onPointerDown={e => { drag.current = e.clientY; e.currentTarget.setPointerCapture(e.pointerId) }} onPointerUp={release} onPointerCancel={() => { drag.current = null }}
        onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); sheetTo((display.sheet + 1) % 3) } }} />
      <Figures route={route} />
      {shown && <div className="sheet-profile">{profile}</div>}
      <div key={index} className="scroll" tabIndex={0} role="group" aria-label={t('results.list')}>{body}</div>
      {foot}
    </section>
  </>
}
