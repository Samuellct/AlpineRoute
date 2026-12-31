// legende des calques overlays actifs
import { t } from '../i18n'
import { useCalc, useDisplay } from '../state/context'
import { selectedIndex } from '../state/display'
import { ALTITUDE_RAMP, altitudeRange } from '../altitude'
import { grade, ignSlope, overlay, route as colors, width } from '../design/lines.gen.json'
import { chevron } from '../design/icons.json'
import { FERRATA, TRAILS } from '../map/trails'
import { STEEP_COLORS, drawnLines, offtrailLines } from '../steep'
import { coordsOf, getSelectedRoute } from '../types'
import type { OverlayId } from '../types'

const SCALE = `linear-gradient(to right, ${overlay.scaleLow}, ${overlay.scaleMid}, ${overlay.scaleHigh})`

const GRADES = (['F', 'PD', 'AD', 'D', 'TD', 'ED'] as const).map(id => ({ grade: id, color: grade[id] }))

// classes et couleurs de la legende officielle du calque (SLOPES.MOUNTAIN-legend.png, relue le 29/12/2026)
const SLOPES = [
  { label: t('legend.slope30'), color: ignSlope.from30 },
  { label: t('legend.slope35'), color: ignSlope.from35 },
  { label: t('legend.slope40'), color: ignSlope.from40 },
  { label: t('legend.slope45'), color: ignSlope.from45 },
]

function Swatch({ label, color }: { label: string; color: string }) {
  return (
    <div className="flex items-center gap-1.5">
      <div className="w-3 h-3 rounded-sm shrink-0" style={{ backgroundColor: color }} />
      <span className="text-[11px] text-ink-soft">{label}</span>
    </div>
  )
}

function LegendBlock({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <span className="text-[10px] text-ink/60 uppercase tracking-wider">{title}</span>
      {children}
    </div>
  )
}

function GradientBar({ left, right, background = SCALE }: { left: string; right: string; background?: string }) {
  return (
    <div className="flex flex-col gap-0.5">
      <div className="h-2 w-full rounded" style={{ background }} />
      <div className="flex justify-between text-[9px] text-ink-mute">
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
            <div className="w-3 h-3 rounded-sm" style={{ backgroundColor: overlay.glacier }} />
            <span className="text-[10px] text-ink-soft">{t('results.glacier')}</span>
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
                <span className="text-[10px] text-ink-soft">{g.grade}</span>
              </div>
            ))}
          </div>
        </LegendBlock>
      )
    case 'segments':
      return (
        <LegendBlock title={t('legend.segments')}>
          <div className="flex items-center gap-1.5">
            <div className="w-4 h-0.5 border-t-2 border-dashed" style={{ borderColor: overlay.segment }} />
            <span className="text-[10px] text-ink-soft">{t('legend.segment')}</span>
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

// memes traits que sur la carte (map/routeLayers.ts)
function RouteLine({ color, core, chevrons }: { color: string; core?: boolean; chevrons?: boolean }) {
  return (
    <svg width="44" height="11" className="rounded-sm bg-paper" aria-hidden="true">
      {chevrons
        ? [0, 1, 2, 3].map(i => <svg key={i} x={i * 10} width="13" height="11" viewBox={chevron.box}><path d={chevron.paths[0]} fill={color} stroke={color} strokeWidth="14" /></svg>)
        : <path d="M2 5.5h40" stroke={color} strokeWidth={width.route} />}
      {core && <path d="M2 5.5h40" stroke={colors.halo} strokeWidth={width.core} />}
    </svg>
  )
}

function TrailLegend() {
  const rows = [
    ...TRAILS.map((s, sac) => ({ ...s, name: t('hiker.grade', { n: sac }) })).slice(1),
    { ...TRAILS[0], name: t('legend.ungraded') },
    { ...FERRATA, name: t('legend.ferrata') },
  ]
  return (
    <LegendBlock title={t('legend.trails')}>
      {rows.map(({ name, color, dash, width: w }) => (
        <div key={name} className="flex items-center gap-1.5">
          {/* meme fond clair que la carte, sinon le violet sombre se perd */}
          <svg width="30" height="10" className="shrink-0 rounded-sm bg-paper" aria-hidden="true">
            <line x1="1" x2="29" y1="5" y2="5" stroke={color} strokeWidth={w * 1.6} strokeDasharray={dash?.map(d => d * w * 1.6).join(' ')} />
          </svg>
          <span className="text-[11px] text-ink-soft">{name}</span>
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
  const offtrail = offtrailLines(route).features.length > 0
  const beyond = !!route?.properties.out_of_profile?.length
  const range = display.overlays.includes('track-altitude') && route ? altitudeRange(coordsOf(route)) : null

  const other = active.length > 0 || steep.length > 0 || drawn || offtrail || beyond || !!range
  if (!other && !trails) return null

  return (
    // a cote du panneau, sinon cachee dessous
    <div className={`absolute left-3 z-10 ${display.sidebarOpen ? 'sm:left-[332px]' : ''}
      bottom-9 ${other ? 'flex' : 'hidden sm:flex'} flex-col gap-2 bg-panel/90 backdrop-blur-sm rounded-lg px-3 py-2 max-w-[180px] max-h-[calc(100%-6rem)] overflow-y-auto shadow-lg`}>
      {offtrail && (
        <LegendBlock title={t('strategy.raster')}><RouteLine color={beyond ? colors.beyond : colors.line} chevrons /></LegendBlock>
      )}
      {beyond && (
        <LegendBlock title={t('results.outOfProfileTitle')}><RouteLine color={colors.beyond} core /></LegendBlock>
      )}
      {drawn && (
        <LegendBlock title={t('legend.drawn')}><RouteLine color={colors.line} core /></LegendBlock>
      )}
      {steep.length > 0 && (
        <LegendBlock title={t('legend.steep')}>
          {[
            { label: t('legend.steepOver45'), color: STEEP_COLORS.steep },
            { label: t('legend.steepOver55'), color: STEEP_COLORS.very },
          ].map(l => (
            <div key={l.label} className="flex items-center gap-1.5">
              <div className="w-4 h-1.5 rounded-full border border-ink box-content" style={{ backgroundColor: l.color }} />
              <span className="text-[10px] text-ink-soft">{l.label}</span>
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
