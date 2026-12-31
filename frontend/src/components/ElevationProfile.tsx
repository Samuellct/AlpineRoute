// profil alti + synchro hover avec la carte
import { useMemo } from 'react'
import { AreaChart, Area, XAxis, YAxis, Tooltip, ReferenceLine, ResponsiveContainer } from 'recharts'
import { t } from '../i18n'
import { useCalc, useDisplay, useRequest } from '../state/context'
import { profileShown, selectedIndex } from '../state/display'
import { departureOf } from '../state/request'
import { hovered, useStore } from '../state/store'
import { formatHour, sunColor, sunPassages, type SunPassage } from '../sun'
import { coordsOf, getSelectedRoute } from '../types'

// haversine simplifiee (m) entre deux points WGS84
function haversine(lon1: number, lat1: number, lon2: number, lat2: number): number {
  const R = 6371000
  const toRad = Math.PI / 180
  const dLat = (lat2 - lat1) * toRad
  const dLon = (lon2 - lon1) * toRad
  const a = Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) * Math.sin(dLon / 2) ** 2
  return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a))
}

interface DataPoint {
  dist: number   // km cumule
  alt: number | null
  index: number
}

// chevron SVG inline (pas de dep externe)
function ChevronUp() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M4 10L8 6L12 10" />
    </svg>
  )
}

function ChevronDown() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M4 6L8 10L12 6" />
    </svg>
  )
}

// bande de soleil, calee sur l'axe des km du graphique (memes marges)
function SunBand({ passages }: { passages: SunPassage[] }) {
  return (
    <div className="flex items-center h-4 pr-5">
      <svg width="60" height="14" viewBox="0 0 60 14" className="shrink-0 text-yellow-300"
        fill="none" stroke="currentColor" strokeWidth="1.3" aria-hidden="true">
        <circle cx="48" cy="7" r="2.6" fill="currentColor" />
        <path d="M48 1v1.6M48 11.4V13M42 7h1.6M52.4 7H54M43.8 2.8l1.1 1.1M51.1 10.1l1.1 1.1M43.8 11.2l1.1-1.1M51.1 3.9l1.1-1.1" />
      </svg>
      <div role="img" aria-label={t('profile.sun')} data-testid="sun-band" className="flex flex-1 h-2.5 rounded-sm overflow-hidden">
        {passages.map(({ segment, value }) => (
          <div key={segment.from_km}
            style={{ flexGrow: segment.to_km - segment.from_km, flexBasis: 0, background: sunColor(value) }} />
        ))}
      </div>
    </div>
  )
}

export default function ElevationProfile() {
  const [request] = useRequest()
  const [{ result }] = useCalc()
  const [display, setDisplay] = useDisplay()
  const hover = useStore(hovered)
  const route = getSelectedRoute(result, selectedIndex(display, result))

  const data: DataPoint[] = useMemo(() => {
    if (!route) return []
    const coords = coordsOf(route)
    let cumDist = 0
    return coords.map((c, i) => {
      if (i > 0) {
        cumDist += haversine(coords[i - 1][0], coords[i - 1][1], c[0], c[1])
      }
      return { dist: Math.round(cumDist) / 1000, alt: c[2], index: i }
    })
  }, [route])

  // rien a tracer si aucune altitude connue
  if (!route || !data.some(d => d.alt != null)) return null
  const shown = profileShown(display, result)

  // profil masque -> juste un petit bouton pour re-ouvrir
  if (!shown) {
    return (
      <button
        onClick={() => setDisplay({ profileHidden: null })}
        className="absolute bottom-2 left-1/2 -translate-x-1/2 z-10
          bg-gray-900/80 hover:bg-gray-800 text-white/80 hover:text-white
          rounded-t px-4 py-1 text-xs backdrop-blur-sm cursor-pointer
          border border-gray-700 border-b-0 transition-colors"
        title={t('profile.show')}
      >
        <ChevronUp />
      </button>
    )
  }

  const passages = sunPassages(route.properties, departureOf(request))
  // longueur dessinee -> km du backend
  const scale = route.properties.distance_km > 0 ? data[data.length - 1].dist / route.properties.distance_km : 1
  const passageLabel = (dist: number) => {
    const p = passages.find(x => dist <= x.segment.to_km * scale) ?? passages[passages.length - 1]
    return `${dist.toFixed(2)} km${p ? ` · ${formatHour(p.hour)}` : ''}`
  }

  // trouver la distance du hover venant de la carte
  const hoverDist = hover !== null && data[hover] ? data[hover].dist : null

  return (
    <div className="absolute bottom-0 left-0 right-0 h-48 z-10 flex flex-col
      bg-gray-900/90 backdrop-blur-sm border-t border-gray-700">
      {/* bouton fermer */}
      <button
        onClick={() => setDisplay({ profileHidden: result })}
        className="absolute top-1 right-2 z-20 text-white/50 hover:text-white
          cursor-pointer p-1 transition-colors"
        title={t('profile.hide')}
      >
        <ChevronDown />
      </button>
      <div className="flex-1 min-h-0">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart
          data={data}
          margin={{ top: 10, right: 20, left: 10, bottom: 5 }}
          // recharts 3 : plus d'activePayload, l'indice arrive en texte
          onMouseMove={e => {
            const i = Number(e.activeTooltipIndex ?? NaN)
            if (data[i]) hovered.set(data[i].index)
          }}
          onMouseLeave={() => hovered.set(null)}
        >
          <defs>
            <linearGradient id="altGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#22c55e" stopOpacity={0.6} />
              <stop offset="95%" stopColor="#22c55e" stopOpacity={0.05} />
            </linearGradient>
          </defs>
          <XAxis
            dataKey="dist"
            type="number"
            domain={['dataMin', 'dataMax']}
            tickFormatter={v => `${v.toFixed(1)}`}
            tick={{ fill: '#9ca3af', fontSize: 11 }}
            stroke="#4b5563"
            label={{ value: 'km', position: 'insideBottomRight', fill: '#9ca3af', fontSize: 11 }}
          />
          <YAxis
            domain={['auto', 'auto']}
            tick={{ fill: '#9ca3af', fontSize: 11 }}
            stroke="#4b5563"
            label={{ value: 'm', position: 'insideTopLeft', fill: '#9ca3af', fontSize: 11 }}
            width={50}
          />
          <Tooltip
            contentStyle={{
              background: 'rgba(17,24,39,0.95)', border: '1px solid #374151',
              borderRadius: 6, fontSize: 12, color: '#fff',
            }}
            formatter={(value) => [`${Math.round(Number(value))} m`, t('overlay.altitude')]}
            labelFormatter={(v) => passageLabel(Number(v))}
          />
          {hoverDist != null && (
            <ReferenceLine x={hoverDist} stroke="#facc15" strokeDasharray="3 3" />
          )}
          <Area
            type="monotone"
            dataKey="alt"
            stroke="#22c55e"
            fill="url(#altGrad)"
            strokeWidth={2}
            dot={false}
            activeDot={{ r: 3, fill: '#facc15' }}
          />
        </AreaChart>
      </ResponsiveContainer>
      </div>
      {passages.length > 0 && <SunBand passages={passages} />}
    </div>
  )
}
