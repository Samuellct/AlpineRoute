// le centre de la vue est-il dans l'emprise d'un fichier de carte ?
import { useEffect, useState } from 'react'
import type { Map } from 'maplibre-gl'

export function useCovered(map: Map | null, bounds: number[] | undefined): boolean {
  const [center, setCenter] = useState<[number, number] | null>(null)
  useEffect(() => {
    if (!map) return
    const look = () => { const { lng, lat } = map.getCenter(); setCenter([lng, lat]) }
    look()
    map.on('moveend', look)
    return () => { map.off('moveend', look) }
  }, [map])
  if (!bounds) return false
  if (!center) return true
  const [west, south, east, north] = bounds
  return center[0] >= west && center[0] <= east && center[1] >= south && center[1] <= north
}
