// ce que montre la vue du moment
import { useEffect, useState } from 'react'
import type { Map } from 'maplibre-gl'

// le centre est-il dans l'emprise d'un fichier de carte ?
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

// assez pres pour distinguer ce qui n'est dessine qu'a partir de ce zoom ?
export function useZoomFrom(map: Map | null, min: number): boolean {
  const [near, setNear] = useState(false)
  useEffect(() => {
    if (!map) return
    const look = () => setNear(map.getZoom() >= min)
    look()
    map.on('zoomend', look)
    return () => { map.off('zoomend', look) }
  }, [map, min])
  return near
}
