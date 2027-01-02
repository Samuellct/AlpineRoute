// ce qu'il faut savoir avant de partir : le plus difficile, puis une ligne par alerte, la plus grave en tete
import { useState, type ReactNode } from 'react'
import { caret, coarse, glacier, info, night, offtrail, leaf, snow, trace, warning, zone } from '../design/icons.json'
import { route as lines, zone as zones } from '../design/lines.gen.json'
import { formatDate, formatMeters } from '../format'
import { mainSource, passageName } from '../passageText'
import { t, tCode } from '../i18n'
import '../i18nMore'
import { alertsOf, type Alert, type Passage } from '../passages'
import { formatHour, latestDeparture } from '../sun'
import type { RouteFeature, ShownResult } from '../types'
import Icon, { type IconData } from './Icon'
import { Group, PassageIcon } from './PassageLine'
import Sign from './Sign'

const ICONS: Record<string, [IconData, string]> = {
  beyond: [warning, 'text-late'], beyond_profile: [warning, 'text-late'], night: [night, 'text-night'], glacier: [glacier, 'text-ice'], snow_possible: [snow, 'text-snow'],
  drawn_trace: [trace, ''], coarse_relief: [coarse, 'text-ink-mute'], dem_fallback: [coarse, 'text-ink-mute'], relief_incomplete: [coarse, 'text-ink-mute'],
  protected_area: [leaf, 'text-leaf'], computed: [offtrail, ''], user_zone: [zone, ''],
}
// utile, mais rien a surveiller en marchant : replie. Le hors sentier calcule n'y va que s'il ne dure pas
const ASIDE = new Set(['drawn_trace', 'snow_image', 'protected_area', 'protected_unknown', 'coarse_relief', 'ungraded_trail', 'elevation_unknown', 'old_data'])
const ASIDE_OFF_M = 100
const isAside = (a: Alert) => ASIDE.has(a.code) || a.code === 'computed' && a.meters! < ASIDE_OFF_M
// ce qui met en cause tout l'itineraire passe avant le detail des passages raides
const isFirst = (a: Alert) => ['beyond', 'beyond_profile', 'access_not_traced', 'profile_check_incomplete'].includes(a.code)
const km = (n: number) => n.toFixed(1).replace('.', ',')

const COLORS: Record<string, string> = { drawn_trace: lines.line, computed: lines.line, user_zone: zones.forbidden }

// foot : toujours visible sous la ligne, a cote du bouton et pas dedans (un lien y serait injoignable)
function Line({ icon, text, small, foot, onPick, children }: { icon?: ReactNode; text: string; small?: ReactNode; foot?: ReactNode; onPick?: () => void; children?: ReactNode }) {
  const [open, setOpen] = useState(false)
  if (onPick) return <li><button type="button" className="line" onClick={onPick}><span className="pi">{icon}</span><span className="grow">{text}<span className="small block-text">{small}</span></span></button></li>
  if (!children) return <li className="line-box"><div className="line">{icon && <span className="pi">{icon}</span>}<span className="grow">{text}{small && <span className="small block-text">{small}</span>}</span></div></li>
  return (
    <li className={open ? 'open' : ''}>
      <button type="button" className="line" aria-expanded={open} onClick={() => setOpen(!open)}>
        {icon && <span className="pi">{icon}</span>}<span className="grow">{text}{small && <span className="small block-text">{small}</span>}</span><Icon icon={caret} size={14} className="turn" />
      </button>
      {foot && <div className="beneath">{foot}</div>}
      {open && <div className="more">{children}</div>}
    </li>
  )
}

export default function Alerts({ result, route, departure, passages, top, picked, line, onPick }: {
  result: ShownResult
  route: RouteFeature
  departure: number
  passages: Passage[]
  top: Passage | null
  picked: number | null
  line: (i: number, more?: { icon?: boolean; name?: string; small?: ReactNode; lean?: boolean }) => ReactNode
  onPick: (p: Passage) => void
}) {
  const p = route.properties
  const beyond = p.out_of_profile ?? []
  const image = p.snow_image, seen = (p.segments ?? []).reduce((m, s) => m + (s.snow_seen === 'snow' ? s.length_m : 0), 0)
  const [first, last] = [image?.days[0], image?.days.at(-1)].map(d => formatDate(d ?? ''))
  const when = first === last ? t('alert.day', { date: first }) : t('alert.days', { from: first, to: last })

  const text = (a: Alert): string => {
    const length = a.meters === undefined ? '' : formatMeters(a.meters)
    switch (a.code) {
      case 'beyond': {
        const reasons = beyond.map(r => tCode('reasons', r.reason) ?? r.reason).join(', ')
        return t(result.status === 'out_of_profile' ? 'alert.none' : 'alert.beyond', { reasons })
      }
      case 'night': {
        const latest = latestDeparture(p)!
        return latest < 0 ? t('results.overADay') : t(a.km < 0 ? 'alert.late' : 'alert.night', { hour: formatHour(latest) })
      }
      case 'glacier': return t('alert.glacier', { length })
      case 'snow_possible': return seen ? t('alert.snowSeen', { length: formatMeters(seen), when }) : t('alert.snow', { length })
      case 'snow_image': return !image?.days.length ? t('alert.noImage') : t(seen || !image.bare_m ? 'alert.snowImage' : 'alert.snowClear', { when })
      case 'drawn_trace': return t('alert.drawn', { length })
      case 'coarse_relief': return t('alert.coarse', { length })
      case 'computed': return t('alert.computed', { length })
      case 'beyond_profile': return length ? t('alert.tooSteep', { length }) : a.detail ?? ''
      case 'steep_short': return t('alert.steepShort', { length })
      case 'ungraded_trail': return length ? t('alert.ungraded', { length }) : a.detail ?? ''
      case 'protected_area': return t('alert.protected')
      case 'protected_unknown': return t('alert.areasUnknown')
      case 'relief_incomplete': return t('alert.holes')
      case 'trails_unknown': return t('alert.noTrails')
      case 'old_data': return t('alert.old', { date: formatDate((p.validity ?? result.validity)?.osm_date ?? '') })
      default: return a.detail ?? a.code
    }
  }

  const more = (a: Alert): ReactNode => {
    switch (a.code) {
      case 'beyond': return <ul>{beyond.map(r => <li key={r.reason}>{tCode('reasons', r.reason) ?? r.reason}, {formatMeters(r.km * 1000)}</li>)}</ul>
      case 'glacier': {
        const years = p.glacier_years
        return years && t('alert.outlines', { years: [...new Set(years)].join(' à ') })
      }
      case 'drawn_trace': return t('alert.notSurveyed')
      case 'computed': return t('alert.notWalked')
      case 'steep_short': return t('alert.worst', { deg: a.deg!, km: km(a.km) })
      case 'protected_area': return p.protected_areas?.length ? p.protected_areas.map(area => (
        <p key={area.name}>
          {area.name}, {formatMeters(area.km * 1000)}<br />
          {t(area.rule === 'advice' ? 'alert.areaAdvice' : 'alert.areaAlpinism')}<br />
          {/^https:/.test(area.url) ? <a className="link" href={area.url} target="_blank" rel="noreferrer">{area.act}</a> : area.act}
        </p>
      )) : a.detail
      case 'snow_possible': case 'snow_image': case 'coarse_relief': case 'ungraded_trail': case 'protected_unknown': case 'relief_incomplete': return a.detail
      default: return null
    }
  }

  const list = alertsOf(result, route, departure)
  const only = (kind: Passage['kind']) => passages.flatMap((p, i) => p.kind === kind && p !== top ? [i] : [])
  const steep = only('steep'), ice = only('glacier')
  const at = (p: Passage) => t(`alert.at.${mainSource(p)}`, { km: km(p.from) })
  const span = (of: number[]) => t('alert.span', { from: km(passages[of[0]].from), to: km(passages[of[of.length - 1]].to) })
  // les ressauts de quelques metres passent derriere les vrais passages raides
  const apart = (a: Alert) => isAside(a) || a.code === 'steep_short' && passages.some(p => p.kind === 'steep')
  const show = (a: Alert, i: number) => {
    const key = `${a.code}-${i}`
    if (a.code === 'beyond_profile' && a.km >= 0) {
      const at = passages.find(p => p.parts.some(s => s.from_km === a.km) && p.kind !== 'steep' && p.kind !== 'glacier')
      return <Line key={key} text={text(a)} icon={<Icon icon={warning} className="text-late" />} small={t('alert.worst', { deg: a.deg!, km: km(a.km) })} onPick={at && (() => onPick(at))} />
    }
    if (a.code === 'steep_short' && !apart(a)) return (
      <Line key={key} text={text(a)} icon={<Sign deg={a.deg!} />} small={<><span className="sr-only">{t('alert.keySteep', { deg: a.deg! })}, </span>{t('alert.at.unknown', { km: km(a.km) })}</>} />
    )
    if (apart(a)) return <Line key={key} text={text(a)}>{more(a)}</Line>
    const [icon, color] = ICONS[a.code] ?? [info, 'text-ink-mute']
    const pi = <Icon icon={icon} className={color} color={COLORS[a.code]} />
    return a.code === 'glacier' && ice.length
      ? <Group key={key} icon={pi} text={text(a)} small={t('alert.crevasses')} inside={picked !== null && ice.includes(picked)}>
        <p>{more(a)}</p><ul>{ice.map(i => line(i, { name: t('passage.at', { km: km(passages[i].from) }) }))}</ul></Group>
      : <Line key={key} text={text(a)} icon={pi} small={a.code === 'glacier' ? t('alert.crevasses') : a.code === 'snow_possible' ? t('alert.summer') : undefined}
        foot={a.code === 'snow_possible' && /^https:/.test(p.avalanche_bulletin ?? '') && <a className="link" href={p.avalanche_bulletin!} target="_blank" rel="noreferrer">{t('alert.bulletin')}</a>}>{more(a)}</Line>
  }
  const aside = list.filter(apart), watch = list.filter(a => !apart(a))
  return <>
    <ul className="block watch" aria-label={t('alert.title')}>
      {top && (top.kind === 'steep'
        // le panneau montre deja les degres, un lecteur d'ecran ne le voit pas
        ? line(passages.indexOf(top), { icon: true, lean: true, name: t('alert.key'), small: <><span className="sr-only">{t('alert.keySteep', { deg: top.deg! })}, </span>{at(top)}</> })
        : <li><button type="button" className="line" onClick={() => onPick(top)}><PassageIcon passage={top} />
          <span className="grow">{t('alert.key')}<span className="small block-text">{passageName(top)}, {at(top)}</span></span></button></li>)}
      {watch.filter(isFirst).map(show)}
      {steep.length === 1 && line(steep[0], { icon: true })}
      {steep.length > 1 && (
        <Group icon={<Sign deg={Math.max(...steep.map(i => passages[i].deg!))} />} small={span(steep)} inside={picked !== null && steep.includes(picked)}
          text={t(top?.kind === 'steep' ? 'alert.otherSteeps' : 'alert.steeps', { n: steep.length })}>
          <ul>{steep.map(i => line(i, { icon: true, name: t('passage.at', { km: km(passages[i].from) }) }))}</ul>
        </Group>
      )}
      {watch.filter(a => !isFirst(a)).map(show)}
      <Line icon={<Sign />} text={t('alert.hazards')} />
    </ul>
    {aside.length > 0 && (
      <ul className="block aside">
        <Group text={t('alert.aside')} side={<span className="len">{aside.length}</span>} inside={false}>
          <ul aria-label={t('alert.aside')}>{aside.map(show)}</ul>
        </Group>
      </ul>
    )}
  </>
}
