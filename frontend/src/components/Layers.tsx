// calques : fond, ce qu'on pose dessus, et la legende de ce qui est affiche
import type { ReactNode } from 'react'
import { avoid, chevron } from '../design/icons.json'
import { dash as dashes, ignSlope, overlay, route, width } from '../design/lines.gen.json'
import { t } from '../i18n'
import '../i18nMore'
import { FERRATA, TRAILS } from '../map/trails'
import { useCalc, useDisplay } from '../state/context'
import { shownRoute, toggled } from '../state/display'
import { STEEP_COLORS } from '../steep'
import type { BasemapId, OverlayId } from '../types'
import Icon from './Icon'
import Panel from './Panel'
import Seg from './Seg'

const BASEMAPS: { id: BasemapId; text: string }[] = [
  { id: 'osm', text: t('basemap.osm') }, { id: 'plan', text: t('basemap.plan') }, { id: 'satellite', text: t('basemap.satellite') },
]
const SCALE = `linear-gradient(to right, ${overlay.scaleLow}, ${overlay.scaleMid}, ${overlay.scaleHigh})`

// memes traits que sur la carte (map/routeLayers.ts) ; dash en largeurs de trait
function Stroke({ color, w = width.route, dash, core, dots, long = 44 }: { color: string; long?: number; w?: number; dash?: number[] | null; core?: boolean; dots?: boolean }) {
  return (
    <svg width={long} height="12" aria-hidden="true">
      <path d={`M1 6h${long - 2}`} stroke={color} strokeWidth={w} strokeDasharray={dash?.map(d => d * w).join(' ')} />
      {core && <path d={`M1 6h${long - 2}`} stroke={route.halo} strokeWidth={width.core} />}
      {dots && <path d={`M1 6h${long - 2}`} stroke={route.halo} strokeWidth={width.steepCore} strokeDasharray={dashes.steep.map(d => d * width.steepCore).join(' ')} />}
    </svg>
  )
}
const Chevrons = () => <span className="flex">{[0, 1, 2].map(i => <Icon key={i} icon={chevron} size={14} color={route.line} />)}</span>
const Swatch = ({ background }: { background: string }) => <span className="swatch" style={{ background }} />

function Legend({ title, rows }: { title: string; rows: [ReactNode, string][] }) {
  return (
    <section className="legend opt-line"><h3>{title}</h3>
      {rows.map(([mark, name]) => <div key={name} className="contents">{mark}<span>{name}</span></div>)}
    </section>
  )
}

export default function Layers({ shown }: { shown: BasemapId | null }) {
  const [{ result }] = useCalc()
  const [display, setDisplay] = useDisplay()
  const { overlays } = display
  const on = (id: OverlayId) => overlays.includes(id)
  const dev = result?.dev_layers ?? []       // cout, altitude : mode developpeur, quand le calcul les porte
  const p = shownRoute(display, result)?.properties
  const kinds = new Set((p?.segments ?? []).map(s => s.kind))
  const choices: { id: OverlayId; text: string; off?: boolean }[] = [
    { id: 'trails', text: t('overlay.trails'), off: shown !== 'osm' },
    { id: 'slopes', text: t('overlay.slopes') }, { id: 'glaciers', text: t('overlay.glaciers') },
    { id: 'alpine-routes', text: t('overlay.traces') },
    ...(['cost', 'altitude'] as const).filter(id => dev.includes(id)).map(id => ({ id, text: t(`overlay.${id}`) })),
  ]
  const line: [ReactNode, string][] = p ? [
    ...(kinds.has('trail') || !kinds.size ? [[<Stroke color={route.line} />, t('passage.trail')] as [ReactNode, string]] : []),
    ...(kinds.has('offtrail') ? [[<Chevrons />, t('passage.offtrail')] as [ReactNode, string]] : []),
    ...(kinds.has('gpx') ? [[<Stroke color={route.line} dash={dashes.gpx} />, t('passage.gpx')] as [ReactNode, string]] : []),
    ...(kinds.has('via_ferrata') ? [[<Stroke color={route.line} dash={FERRATA.dash} />, t('passage.via_ferrata')] as [ReactNode, string]] : []),
    ...(p.drawn_spans?.length ? [[<Stroke color={route.line} core />, t('passage.drawn')] as [ReactNode, string]] : []),
    ...(p.steep_passages?.length ? [
      [<Stroke color={STEEP_COLORS.steep} w={width.steep} dots />, t('legend.steepOver45')] as [ReactNode, string],
      [<Stroke color={STEEP_COLORS.very} w={width.steep} dots />, t('legend.steepOver55')] as [ReactNode, string],
    ] : []),
    ...((p.segments ?? []).some(s => s.relief === 'copernicus_30m') ? [[<Swatch background={route.coarse} />, t('legend.coarse')] as [ReactNode, string]] : []),
    ...(display.avoided ? [[<Icon icon={avoid} color={route.avoided} />, t('legend.avoided')] as [ReactNode, string]] : []),
    ...((result?.routes?.length ?? 0) > 1 ? [[<Stroke color={route.other} w={width.other} />, t('legend.other')] as [ReactNode, string]] : []),
  ] : []

  return (
    <Panel title={t('basemap.overlays')} className="layers">
      <Seg label={t('basemap.title')} options={BASEMAPS} value={display.basemap} onChange={basemap => setDisplay({ basemap })} />
      <div className="checks">
        {choices.map(c => (
          <label key={c.id} className={`opt ${c.off ? 'off' : ''}`}>
            <input type="checkbox" checked={on(c.id) && !c.off} disabled={c.off} onChange={() => setDisplay({ overlays: toggled(overlays, c.id) })} />{c.text}
          </label>
        ))}
      </div>
      {line.length > 0 && <Legend title={t('legend.route')} rows={line} />}
      {shown === 'osm' && on('trails') && (
        <section className="opt-line grades"><h3 className="small">{t('legend.trails')}</h3>
          <ul className="six">
            {TRAILS.map((s, n) => n > 0 && <li key={n}><Stroke {...s} w={s.width * 1.8} long={26} />{t('hiker.grade', { n })}</li>)}
          </ul>
          <ul className="two">
            <li className="row"><Stroke {...TRAILS[0]} w={TRAILS[0].width * 1.8} long={26} />{t('legend.ungraded')}</li>
            <li className="row"><Stroke {...FERRATA} w={FERRATA.width * 1.8} long={26} />{t('passage.via_ferrata')}</li>
          </ul>
        </section>
      )}
      {on('slopes') && <Legend title={t('overlay.slopes')} rows={[
        [<Swatch background={ignSlope.from30} />, t('legend.slope30')], [<Swatch background={ignSlope.from35} />, t('legend.slope35')],
        [<Swatch background={ignSlope.from40} />, t('legend.slope40')], [<Swatch background={ignSlope.from45} />, t('legend.slope45')],
      ]} />}
      {on('alpine-routes') && <Legend title={t('overlay.traces')} rows={[[<Stroke color={overlay.segment} w={3.5} />, t('legend.recorded')], [<Stroke color={overlay.segment} w={3.5} dash={dashes.segment} />, t('legend.drawn')]]} />}
      {(['cost', 'altitude'] as const).filter(id => on(id) && dev.includes(id)).map(id => (
        <Legend key={id} title={t(`overlay.${id}`)} rows={[[<Swatch background={SCALE} />, t('legend.scale')]]} />
      ))}
    </Panel>
  )
}
