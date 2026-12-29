// basemap + overlays
import { useApp } from '../context'
import { MT_KEY } from '../maptiler'
import type { BasemapId, DevLayer, OverlayId } from '../types'

const basemaps = [
  { id: 'plan', label: 'Plan IGN' },
  { id: 'satellite', label: 'Photos IGN' },
  { id: 'topo-global', label: 'Topo' },
  { id: 'satellite-global', label: 'Satellite' },
].filter((b): b is { id: BasemapId; label: string } => !!MT_KEY || !b.id.includes('global'))

// cout et altitude : calques dev, seulement si le calcul les porte
const DEV_OVERLAYS: OverlayId[] = ['cost', 'altitude']

const overlays: { id: OverlayId; label: string }[] = [
  { id: 'track-altitude', label: 'Altitude du tracé' },
  { id: 'slopes', label: 'Pentes' },
  { id: 'glaciers', label: 'Glaciers' },
  { id: 'cost', label: 'Coût' },
  { id: 'alpine-routes', label: 'Traces' },
  { id: 'segments', label: 'Segments' },
  { id: 'altitude', label: 'Altitude' },
]

export default function BasemapSelector() {
  const { state, dispatch } = useApp()
  const devLayers: OverlayId[] = (state.routeResult?.dev_layers ?? []) as DevLayer[]
  const shown = overlays.filter(o => o.id === 'track-altitude' ? !!state.routeResult
    : !DEV_OVERLAYS.includes(o.id) || devLayers.includes(o.id))

  return (
    <div className="absolute bottom-7 right-3 flex flex-col gap-2 z-10">
      {/* calques */}
      <div className="flex flex-col gap-0.5">
        <span className="text-[10px] text-white/60 uppercase tracking-wider px-1">Calques</span>
        {shown.map(o => {
          const active = state.activeOverlays.includes(o.id)
          return (
            <button
              key={o.id}
              onClick={() => dispatch({ type: 'TOGGLE_OVERLAY', overlay: o.id })}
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
        <span className="text-[10px] text-white/60 uppercase tracking-wider px-1">Fond</span>
        {basemaps.map(b => (
          <button
            key={b.id}
            onClick={() => dispatch({ type: 'SET_BASEMAP', basemap: b.id })}
            className={`px-3 py-1.5 text-xs rounded shadow cursor-pointer
              ${state.basemap === b.id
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
