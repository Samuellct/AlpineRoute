// profil : altitude selon l'heure, terrain au-dessus, soleil dessous. Survol synchronise avec la carte
import { useMemo } from 'react'
import { Area, AreaChart, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { sun as sunIcon } from '../design/icons.json'
import { marker, profile, route as lines } from '../design/lines.gen.json'
import { formatKm } from '../format'
import { passageColor } from '../passageText'
import { t } from '../i18n'
import { hoursAt, terrainOf, type Passage } from '../passages'
import { useRequest } from '../state/context'
import { departureOf } from '../state/request'
import { hovered, useStore } from '../state/store'
import { kmAlong } from '../steep'
import { formatHour, sunColor, sunPassages } from '../sun'
import { coordsOf, type RouteFeature } from '../types'
import Icon from './Icon'

const MAX_POINTS = 600
// sur la largeur du graphique, un passage court garde environ 3 px
const MIN_SHARE = 0.004

interface DataPoint { x: number; km: number; alt: number | null; index: number }

// graduations rondes : tous les quarts d'heure, demi-heures, heures... ou km
function ticks(from: number, to: number, hours: boolean): number[] {
  const step = (hours ? [0.25, 0.5, 1, 2, 3, 6] : [0.25, 0.5, 1, 2, 5, 10]).find(s => (to - from) / s <= 6) ?? 12
  const out: number[] = []
  for (let x = Math.ceil(from / step) * step; x < to - step * 0.2; x += step) out.push(x)
  return out
}

export default function ElevationProfile({ route, passages, picked, avoided }: {
  route: RouteFeature
  passages: Passage[]
  picked: number | null
  avoided: number[]
}) {
  const [request] = useRequest()
  const hover = useStore(hovered)
  const p = route.properties
  const departure = departureOf(request)
  const hours = useMemo(() => hoursAt(p), [p])
  // abscisse : l'heure si on connait la duree, le km sinon
  const at = useMemo(() => hours ? (km: number) => departure + hours(km) : (km: number) => km, [hours, departure])

  const data: DataPoint[] = useMemo(() => {
    const coords = coordsOf(route), km = kmAlong(route)
    const every = Math.ceil(coords.length / MAX_POINTS)
    return coords.map((c, index) => ({ x: at(km[index]), km: km[index], alt: c[2], index })).filter((_, i) => i % every === 0 || i === coords.length - 1)
  }, [route, at])
  const axis = useMemo(() => {
    const alts = data.map(d => d.alt).filter((a): a is number => a != null)
    const [low, high] = [Math.floor(Math.min(...alts) / 100) * 100, Math.ceil(Math.max(...alts) / 100) * 100]
    return [low, Math.max(high, low + 100)]
  }, [data])

  const from = at(0), to = at(p.distance_km)
  const terrain = useMemo(() => terrainOf(p), [p])
  const sun = sunPassages(p, departure)
  const spot = hover === null ? null : data.find(d => d.index >= hover)
  const band = (start: number, end: number, color: string, opacity: number, key: string) => {
    const a = at(start)
    return <ReferenceArea key={key} x1={a} x2={Math.min(to, Math.max(at(end), a + (to - from) * MIN_SHARE))} fill={color} fillOpacity={opacity} stroke="none" ifOverflow="hidden" />
  }

  return (
    <>
      <div className="terrain" aria-hidden="true">
        {terrain.map(q => (
          <i key={q.from} style={{ flex: `${at(q.to) - at(q.from)} 1 0`, background: q.kind === 'offtrail'
            ? `repeating-linear-gradient(90deg, ${lines.line} 0 7px, transparent 7px 11px)` : passageColor(q) }} />
        ))}
      </div>
      <div className="chart">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data} margin={{ top: 8, right: 2, left: 0, bottom: 0 }} accessibilityLayer={false}
            // recharts 3 : plus d'activePayload, l'indice arrive en texte
            onMouseMove={e => { const d = data[Number(e.activeTooltipIndex ?? NaN)]; if (d) hovered.set(d.index) }}
            onMouseLeave={() => hovered.set(null)}>
            <XAxis dataKey="x" type="number" domain={[from, to]} ticks={ticks(from, to, !!hours)} height={20} interval="preserveStart"
              tickFormatter={v => (hours ? formatHour(Number(v)) : formatKm(Number(v))).replaceAll(' ', '\u00a0')} tick={{ fill: profile.label, fontSize: 12 }} tickLine={false} stroke={profile.axis} />
            <YAxis domain={axis} ticks={[axis[0], (axis[0] + axis[1]) / 2, axis[1]]} tickFormatter={v => `${Math.round(Number(v))}\u00a0m`}
              tick={{ fill: profile.label, fontSize: 12 }} tickLine={false} axisLine={false} width={50} tickMargin={2} />
            <Tooltip cursor={{ stroke: profile.axis }}
              contentStyle={{ background: 'var(--color-panel)', border: '1px solid var(--color-line)', borderRadius: 6, fontSize: 12, padding: '4px 8px', color: 'var(--color-ink)' }}
              formatter={value => [`${Math.round(Number(value))} m`, t('overlay.altitude')]}
              labelFormatter={(v, items) => `${formatKm(Number((items?.[0]?.payload as DataPoint | undefined)?.km ?? 0))}${hours ? `, ${formatHour(Number(v))}` : ''}`} />
            {picked !== null && passages[picked] && !avoided.includes(picked) && band(passages[picked].from, passages[picked].to, lines.picked, 0.25, 'picked')}
            {passages.flatMap((q, i) => avoided.includes(i) ? [band(q.from, q.to, lines.avoided, 0.35, `a${i}`)]
              : q.kind === 'steep' ? [band(q.from, q.to, lines.steep, 0.4, `s${i}`), ...q.very.map(([a, b]) => band(a, b, lines.verySteep, 0.7, `v${i}-${a}`))] : [])}
            {spot && <ReferenceLine x={spot.x} stroke={marker.edge} strokeDasharray="3 3" />}
            <Area type="linear" dataKey="alt" stroke={profile.line} strokeWidth={1.5} fill={profile.line} fillOpacity={0.06} dot={false}
              activeDot={{ r: 3, fill: marker.edge }} isAnimationActive={false} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      {sun.length > 0 && (
        <div className="sun-band">
          <Icon icon={sunIcon} size={14} className="text-sun" />
          <div role="img" aria-label={t('profile.sun')} data-testid="sun-band">
            {sun.map(({ segment, value }) => (
              <i key={segment.from_km} style={{ flex: `${Math.max(1e-4, at(segment.to_km) - at(segment.from_km))} 1 0`, background: sunColor(value) }} />
            ))}
          </div>
        </div>
      )}
    </>
  )
}
