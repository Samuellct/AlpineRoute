// calques facultatifs de la carte et relief 3D, sans rendu
import { useEffect, useRef } from 'react'
import { LngLatBounds, type Map } from 'maplibre-gl'
import {
  useAltitudeOverlay, useCostOverlay, useGlaciersOverlay, useSlopesOverlay, useTracesOverlay,
} from '../hooks/useOverlays'
import { pmtilesUrl } from '../map/pmtiles'
import { useDisplay } from '../state/context'
import { shownRoute } from '../state/display'
import { coordsOf, type MapFile, type OverlayId, type RouteFeature, type ShownResult } from '../types'

// vue de depart en 3D : du bout le plus bas vers le plus haut, le versant fait face et ne cache pas le trace
function facing(map: Map, route: RouteFeature) {
  const c = coordsOf(route), a = c[0], b = c[c.length - 1]
  const [low, high] = (a[2] ?? 0) <= (b[2] ?? 0) ? [a, b] : [b, a]
  const east = (high[0] - low[0]) * Math.cos(low[1] * Math.PI / 180)
  const { clientWidth: w, clientHeight: h } = map.getContainer()
  const box = c.reduce((b, p) => b.extend([p[0], p[1]]), new LngLatBounds()), view = map.getBounds()
  // zoome ailleurs : on garde sa vue, inclinee seulement
  if (!view.contains(box.getSouthWest()) || !view.contains(box.getNorthEast())) return {}
  return {
    center: box.getCenter(),
    bearing: Math.atan2(east, high[1] - low[1]) * 180 / Math.PI,
    // la fiche et le profil couvrent la gauche et le bas, la feuille le bas
    offset: (w <= 760 ? [0, -h * 0.2] : [130, -90]) as [number, number],
  }
}

export default function MapOverlays({ map, overlays, result, relief }: {
  map: Map | null
  overlays: OverlayId[]
  result: ShownResult | null
  relief: MapFile | undefined     // demande et disponible
}) {
  useSlopesOverlay(map, overlays)
  useGlaciersOverlay(map, overlays)
  useCostOverlay(map, overlays, result)
  useTracesOverlay(map, overlays)
  useAltitudeOverlay(map, overlays, result)

  const shown = shownRoute(useDisplay()[0], result)
  const route = useRef(shown)
  useEffect(() => { route.current = shown })

  // -- relief 3D : charge a la premiere demande, a sa vraie hauteur --
  useEffect(() => {
    if (!map || !relief) return
    if (!map.getSource('relief')) {
      map.addSource('relief', { type: 'raster-dem', url: pmtilesUrl(relief.url), tileSize: 512, encoding: 'mapbox' })
    }
    map.setTerrain({ source: 'relief', exaggeration: 1 })
    const before = map.getBearing()
    map.easeTo({ pitch: 60, ...(route.current && facing(map, route.current)), duration: 500 })
    return () => {
      map.setTerrain(null)
      map.easeTo({ pitch: 0, bearing: before, duration: 500 })
    }
  }, [map, relief])

  return null
}
