// basemap + overlays
import { t } from '../i18n'
import { useCalc, useDisplay } from '../state/context'
import { toggled } from '../state/display'
import { MT_KEY } from '../maptiler'
import type { BasemapId, DevLayer, OverlayId } from '../types'

const basemaps = [
  { id: 'plan', label: t('basemap.plan') },
  { id: 'satellite', label: t('basemap.satellite') },
  { id: 'topo-global', label: t('basemap.topo') },
  { id: 'satellite-global', label: t('basemap.satelliteGlobal') },
].filter((b): b is { id: BasemapId; label: string } => !!MT_KEY || !b.id.includes('global'))

// cout et altitude : calques dev, seulement si le calcul les porte
const DEV_OVERLAYS: OverlayId[] = ['cost', 'altitude']

const overlays: { id: OverlayId; label: string }[] = [
  { id: 'track-altitude', label: t('overlay.trackAltitude') },
  { id: 'slopes', label: t('overlay.slopes') },
  { id: 'glaciers', label: t('overlay.glaciers') },
  { id: 'cost', label: t('overlay.cost') },
  { id: 'alpine-routes', label: t('overlay.traces') },
  { id: 'segments', label: t('overlay.segments') },
  { id: 'altitude', label: t('overlay.altitude') },
]

export default function BasemapSelector() {
  const [{ result }] = useCalc()
  const [display, setDisplay] = useDisplay()
  const devLayers: OverlayId[] = (result?.dev_layers ?? []) as DevLayer[]
  const shown = overlays.filter(o => o.id === 'track-altitude' ? !!result
    : !DEV_OVERLAYS.includes(o.id) || devLayers.includes(o.id))

  return (
    <div className="absolute bottom-7 right-3 flex flex-col gap-2 z-10">
      {/* calques */}
      <div className="flex flex-col gap-0.5">
        <span className="text-[10px] text-white/60 uppercase tracking-wider px-1">{t('basemap.overlays')}</span>
        {shown.map(o => {
          const active = display.overlays.includes(o.id)
          return (
            <button
              key={o.id}
              onClick={() => setDisplay({ overlays: toggled(display.overlays, o.id) })}
              className={`px-3 py-1 text-xs rounded shadow cursor-pointer
                ${active
                  ? 'bg-blue-600 text-white font-semibold'
                  : 'bg-gray-800/80 text-white/70 hover:bg-gray-700/90'
                }`}
            >
              {o.label}
            </button>
          )
        })}
      </div>

      {/* separator */}
      <div className="border-t border-white/20" />

      {/* basemaps (exclusif) */}
      <div className="flex flex-col gap-0.5">
        <span className="text-[10px] text-white/60 uppercase tracking-wider px-1">{t('basemap.title')}</span>
        {basemaps.map(b => (
          <button
            key={b.id}
            onClick={() => setDisplay({ basemap: b.id })}
            className={`px-3 py-1.5 text-xs rounded shadow cursor-pointer
              ${display.basemap === b.id
                ? 'bg-white text-gray-900 font-semibold'
                : 'bg-gray-800/80 text-white hover:bg-gray-700/90'
              }`}
          >
            {b.label}
          </button>
        ))}
      </div>
    </div>
  )
}
