// export GPX (ecrit par le serveur), et GeoJSON en mode dev
import { useState } from 'react'
import { errorText, exportGPX } from '../api'
import { tripName } from '../place'
import { useRequest } from '../state/context'
import type { RouteFeature, ShownResult } from '../types'

function download(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

export function useExport(result: ShownResult, route: RouteFeature, stale: boolean) {
  const [{ start, end }] = useRequest()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const p = route.properties
  const baseName = `Izardo_${p.distance_km}km_D+${p.dplus_m}m${p.rank > 1 ? `_alt${p.rank - 1}` : ''}`

  async function gpx() {
    setBusy(true)
    setError(null)
    try {
      // perime, le trace ne va plus forcement d'un point a l'autre : pas de noms
      const name = p.variant_name ?? (start && end && !stale ? tripName(start, end) : undefined) ?? baseName
      download(await exportGPX(result, route, name, stale), `${baseName}.gpx`)
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const geojson = result.dev_layers?.length ? () => {
    const fc = { type: 'FeatureCollection', ...(stale && { stale: true }), features: [route] }
    download(new Blob([JSON.stringify(fc, null, 2)], { type: 'application/geo+json' }), `${baseName}.geojson`)
  } : null

  return { gpx, geojson, busy, error }
}
