// legende des calques overlays actifs
import { t } from '../i18n'
import { useCalc, useDisplay } from '../state/context'
import { selectedIndex } from '../state/display'
import { ALTITUDE_RAMP, ROUTE_COLOR, altitudeRange } from '../altitude'
import { FERRATA, TRAILS } from '../map/trails'
import { STEEP_COLORS, drawnLines } from '../steep'
import { coordsOf, getSelectedRoute } from '../types'
import type { OverlayId } from '../types'

// gradient css vert -> jaune -> rouge
const GRADIENT_GYR = 'linear-gradient(to right, #22c55e, #eab308, #ef4444)'

// cotations alpines et couleurs (match useOverlays)
const GRADES = [
  { grade: 'F', color: '#22c55e' },
  { grade: 'PD', color: '#3b82f6' },
  { grade: 'AD', color: '#f97316' },
  { grade: 'D', color: '#dc2626' },
  { grade: 'TD', color: '#9333ea' },
  { grade: 'ED', color: '#6d28d9' },
]

// classes et couleurs de la legende officielle du calque (SLOPES.MOUNTAIN-legend.png, relue le 29/12/2026)
const SLOPES = [
  { label: t('legend.slope30'), color: '#f1e70b' },
  { label: t('legend.slope35'), color: '#f86f21' },
  { label: t('legend.slope40'), color: '#e3035b' },
  { label: t('legend.slope45'), color: '#cb87ba' },
]

function Swatch({ label, color }: { label: string; color: string }) {
  return (
    <div className="flex items-center gap-1.5">
      <div className="w-3 h-3 rounded-sm shrink-0" style={{ backgroundColor: color }} />
      <span className="text-[11px] text-gray-200">{label}</span>
    </div>
  )
}

function LegendBlock({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <span className="text-[10px] text-white/60 uppercase tracking-wider">{title}</span>
      {children}
    </div>
  )
}

function GradientBar({ left, right, background = GRADIENT_GYR }: { left: string; right: string; background?: string }) {
  return (
    <div className="flex flex-col gap-0.5">
      <div className="h-2 w-full rounded" style={{ background }} />
      <div className="flex justify-between text-[9px] text-gray-400">
        <span>{left}</span>
        <span>{right}</span>
      </div>
    </div>
  )
}

// legende specifique par calque
function OverlayLegend({ id }: { id: OverlayId }) {
  switch (id) {
    case 'slopes':
      return (
        <LegendBlock title={t('overlay.slopes')}>
          {SLOPES.map(s => <Swatch key={s.label} {...s} />)}
        </LegendBlock>
      )
    case 'glaciers':
      return (
        <LegendBlock title={t('overlay.glaciers')}>
          <div className="flex items-center gap-1.5">
            <div className="w-3 h-3 rounded-sm bg-blue-400/70" />
            <span className="text-[10px] text-gray-300">{t('results.glacier')}</span>
          </div>
        </LegendBlock>
      )
    case 'cost':
      return (
        <LegendBlock title={t('legend.cost')}>
          <GradientBar left={t('legend.low')} right={t('legend.high')} />
        </LegendBlock>
      )
    case 'alpine-routes':
      return (
        <LegendBlock title={t('legend.traces')}>
          <div className="flex flex-wrap gap-x-2 gap-y-0.5">
            {GRADES.map(g => (
              <div key={g.grade} className="flex items-center gap-1">
                <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: g.color }} />
                <span className="text-[10px] text-gray-300">{g.grade}</span>
              </div>
            ))}
          </div>
        </LegendBlock>
      )
    case 'segments':
      return (
        <LegendBlock title={t('legend.segments')}>
          <div className="flex items-center gap-1.5">
            <div className="w-4 h-0.5 border-t-2 border-dashed border-yellow-500" />
            <span className="text-[10px] text-gray-300">{t('legend.segment')}</span>
          </div>
        </LegendBlock>
      )
    case 'altitude':
      return (
        <LegendBlock title={t('legend.altitude')}>
          <GradientBar left={t('legend.lowest')} right={t('legend.highest')} />
        </LegendBlock>
      )
    default:
      return null
  }
}

function TrailLegend() {
  const rows = [
    ...TRAILS.map((s, sac) => ({ ...s, name: t('hiker.grade', { n: sac }) })).slice(1),
    { ...TRAILS[0], name: t('legend.ungraded') },
    { ...FERRATA, name: t('legend.ferrata') },
  ]
  return (
    <LegendBlock title={t('legend.trails')}>
      {rows.map(({ name, color, dash, width }) => (
        <div key={name} className="flex items-center gap-1.5">
          {/* meme fond clair que la carte, sinon le violet sombre se perd */}
          <svg width="30" height="10" className="shrink-0 rounded-sm bg-stone-50" aria-hidden="true">
            <line x1="1" x2="29" y1="5" y2="5" stroke={color} strokeWidth={width * 1.6} strokeDasharray={dash?.map(d => d * width * 1.6).join(' ')} />
          </svg>
          <span className="text-[11px] text-gray-200">{name}</span>
        </div>
      ))}
    </LegendBlock>
  )
}

export default function Legend({ trails }: { trails: boolean }) {
  const [{ result }] = useCalc()
  const [display] = useDisplay()
  // cout et altitude n'existent que si le calcul porte ces calques dev
  const dev: string[] = result?.dev_layers ?? []
  const active = display.overlays.filter(id => id !== 'track-altitude' && (id !== 'cost' && id !== 'altitude') || dev.includes(id))

  const route = getSelectedRoute(result, selectedIndex(display, result))
  const steep = route?.properties.steep_passages ?? []
  const drawn = drawnLines(route).features.length > 0
  const range = display.overlays.includes('track-altitude') && route ? altitudeRange(coordsOf(route)) : null

  const other = active.length > 0 || steep.length > 0 || drawn || !!range
  if (!other && !trails) return null

  return (
    // a cote du panneau, sinon cachee dessous
    <div className={`absolute left-3 z-10 ${display.sidebarOpen ? 'sm:left-[332px]' : ''}
      bottom-9 ${other ? 'flex' : 'hidden sm:flex'} flex-col gap-2 bg-gray-900/90 backdrop-blur-sm rounded-lg px-3 py-2 max-w-[180px] shadow-lg`}>
      {drawn && (
        <LegendBlock title={t('legend.drawn')}>
          <div className="border-t-[3px] border-dashed bg-white" style={{ borderColor: ROUTE_COLOR }} />
        </LegendBlock>
      )}
      {steep.length > 0 && (
        <LegendBlock title={t('legend.steep')}>
          {[
            { label: t('legend.steepOver45'), color: STEEP_COLORS.steep },
            { label: t('legend.steepOver55'), color: STEEP_COLORS.very },
          ].map(l => (
            <div key={l.label} className="flex items-center gap-1.5">
              <div className="w-4 h-1.5 rounded-full border border-white box-content" style={{ backgroundColor: l.color }} />
              <span className="text-[10px] text-gray-300">{l.label}</span>
            </div>
          ))}
        </LegendBlock>
      )}
      {range && (
        <LegendBlock title={t('overlay.trackAltitude')}>
          <GradientBar left={`${Math.round(range[0])} m`} right={`${Math.round(range[1])} m`}
            background={`linear-gradient(to right, ${ALTITUDE_RAMP.join(', ')})`} />
        </LegendBlock>
      )}
      {active.map(id => (
        <OverlayLegend key={id} id={id} />
      ))}
      {/* au telephone elle couvrirait la carte : a revoir avec les ecrans */}
      {trails && <div className="hidden sm:block"><TrailLegend /></div>}
    </div>
  )
}
