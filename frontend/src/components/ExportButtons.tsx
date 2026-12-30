// export GPX + GeoJSON
import { useApp, isStale } from '../context'
import { getSelectedRoute } from '../types'
import { toGPX } from '../gpx'

function downloadFile(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

export default function ExportButtons() {
  const { state } = useApp()
  if (!state.routeResult) return null

  const route = getSelectedRoute(state.routeResult, state.selectedRouteIndex)
  if (!route) return null

  const p = route.properties
  const stale = isStale(state)
  const suffix = p.route_index > 0 ? `_alt${p.route_index}` : ''
  const baseName = `AlpineRoute_${p.distance_km}km_D+${p.dplus_m}m${suffix}`

  function exportGPX() {
    const gpx = toGPX(state.routeResult!, route!, p.variant_name ?? baseName, stale)
    downloadFile(gpx, `${baseName}.gpx`, 'application/gpx+xml')
  }

  function exportGeoJSON() {
    const fc = {
      type: 'FeatureCollection',
      ...(stale && { stale: true }),
      features: [route],
    }
    downloadFile(JSON.stringify(fc, null, 2), `${baseName}.geojson`, 'application/geo+json')
  }

  return (
    <div className="flex gap-2">
      <button
        onClick={exportGPX}
        className="flex-1 py-1.5 text-xs bg-gray-800 hover:bg-gray-700 rounded cursor-pointer"
      >
        {stale ? 'Export GPX périmé' : 'Export GPX'}
      </button>
      <button
        onClick={exportGeoJSON}
        className="flex-1 py-1.5 text-xs bg-gray-800 hover:bg-gray-700 rounded cursor-pointer"
      >
        {stale ? 'Export GeoJSON périmé' : 'Export GeoJSON'}
      </button>
    </div>
  )
}
