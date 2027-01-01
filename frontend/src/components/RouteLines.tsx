// l'itineraire sur la carte : un trait par nature, passages, autres itineraires, zones. Sans rendu
import { useCallback, useEffect, useRef } from 'react'
import { LngLatBounds, type GeoJSONSource, type Map, type MapMouseEvent, type Marker } from 'maplibre-gl'
import { avoid, start as startIcon } from '../design/icons.json'
import { marker as pin, route as lines, zone } from '../design/lines.gen.json'
import { useNarrow } from '../hooks/useNarrow'
import { t } from '../i18n'
import '../i18nMore'
import { chevronMarks } from '../map/chevrons'
import { markerOf } from '../map/marker'
import { addRouteLayers } from '../map/routeLayers'
import { passagesOf } from '../passages'
import { useCalc, useDisplay, useRequest } from '../state/context'
import { avoidedOf, pickedPassage, profileShown, resultShown, selectedIndex, shownRoute } from '../state/display'
import { useZones } from '../state/queries'
import { hot, hovered } from '../state/store'
import { coarseLines, collection, cutter, drawnLines, kmAlong, offtrailLines, steepLines, terrainLines } from '../steep'
import { coordsOf, type RouteFeature, type ZoneType } from '../types'

// la carte n'a pas besoin du z (et un z null n'est pas une position GeoJSON valide)
const to2D = (f: RouteFeature, properties = {}): GeoJSON.Feature<GeoJSON.LineString> => ({
  type: 'Feature', properties, geometry: { type: 'LineString', coordinates: coordsOf(f).map(c => [c[0], c[1]]) },
})

const TOUCH = ['alt-routes-touch', 'route-touch']

export default function RouteLines({ map }: { map: Map }) {
  const [request] = useRequest()
  const [{ result }] = useCalc()
  const [display, setDisplay] = useDisplay()
  const { data: zones } = useZones()
  const index = selectedIndex(display, result)
  const selected = shownRoute(display, result)
  const picked = pickedPassage(display, selected), avoided = avoidedOf(display, selected)
  const onResult = resultShown(display, result), withProfile = profileShown(display, result)
  const narrow = useNarrow()
  const { drawing } = display
  const now = useRef({ request, display, result })
  useEffect(() => { now.current = { request, display, result } })

  // avant tout autre effet : les couches existent pour la suite
  useEffect(() => {
    if (!map.getSource('route')) addRouteLayers(map)
    const click = (e: MapMouseEvent) => {
      const { request, display, result } = now.current
      if (display.drawing || display.drawnZone || display.placing || !request.start || !request.end) return
    const route = shownRoute(display, result)
      if (!route || !result || !map.getLayer('route-touch')) return
      const under = (layer: string) => map.queryRenderedFeatures(e.point, { layers: [layer] })
      if (under('route-touch').length) {
        const index = passageAt(map, route, e.point)
        return setDisplay({ passage: index === null ? null : { of: route, index }, editing: null, sheet: display.sheet || 1 })
      }
      const other = under('alt-routes-touch')[0]
      if (other) setDisplay({ selected: { of: result, index: other.properties.index }, passage: null, editing: null })
    }
    const over = () => { map.getCanvas().style.cursor = 'pointer' }
    const out = () => { map.getCanvas().style.cursor = '' }
    map.on('click', click)
    map.on('mouseenter', TOUCH, over)
    map.on('mouseleave', TOUCH, out)
    return () => {
      map.off('click', click)
      map.off('mouseenter', TOUCH, over)
      map.off('mouseleave', TOUCH, out)
    }
  }, [map, setDisplay])

  const put = useCallback((id: string, data: GeoJSON.FeatureCollection) => (map.getSource(id) as GeoJSONSource | undefined)?.setData(data), [map])

  // -- itineraire regarde, et les autres en gris --
  useEffect(() => {
    put('route', terrainLines(selected))
    put('steep', steepLines(selected))
    put('drawn', drawnLines(selected))
    put('coarse', coarseLines(selected))
    put('alt-routes', { type: 'FeatureCollection', features: (result?.routes ?? []).flatMap((r, i) => i === index ? [] : [to2D(r, { index: i })]) })
  }, [map, put, result, selected, index])

  // -- passage ouvert dans la fiche, passages ecartes --
  useEffect(() => {
    const passages = selected ? passagesOf(selected.properties) : []
    const cut = selected && cutter(selected)
    const line = (i: number) => cut!(passages[i].from, passages[i].to)
    put('picked', collection(picked !== null && passages[picked] ? [line(picked)] : []))
    put('avoided', collection(avoided.map(line)))
    const signs = avoided.map(i => {
      const mid = (passages[i].from + passages[i].to) / 2
      return markerOf(avoid, 20, lines.avoided, t('legend.avoided')).setLngLat(cut!(mid, mid).geometry.coordinates[0] as [number, number]).addTo(map)
    })
    return () => signs.forEach(m => m.remove())
  }, [map, put, selected, picked, avoided])

  // -- itineraire survole dans la liste --
  useEffect(() => {
    return hot.subscribe(() => {
      const i = hot.get() ? (result?.routes ?? []).indexOf(hot.get()!) : -1
      map.setPaintProperty('alt-routes-line', 'line-color', ['case', ['==', ['get', 'index'], i], pin.edge, lines.other])
      map.setPaintProperty('alt-routes-line', 'line-width', ['case', ['==', ['get', 'index'], i], 3.5, 2])
    })
  }, [map, result])

  // -- cadrage : a l'arrivee d'un resultat, puis quand la place change autour de la carte --
  const { sheet } = display
  useEffect(() => {
    if (!selected || !onResult) return
    const { clientWidth: w, clientHeight: h } = map.getContainer()
    const under = narrow ? h * [withProfile ? 0.36 : 156 / h, 0.58, 0.58][sheet] : withProfile ? 180 : 0
    const padding = narrow ? { left: 36, right: 64, top: 80, bottom: under + 52 } : { left: 350, right: 90, top: 50, bottom: under + 50 }
    // fenetre minuscule : des marges plus grandes que la carte seraient refusees
    if (padding.left + padding.right > w - 20 || padding.top + padding.bottom > h - 20) return
    const box = coordsOf(selected).reduce((b, c) => b.extend([c[0], c[1]]), new LngLatBounds())
    map.fitBounds(box, { padding, duration: 260, maxZoom: 16.5, pitch: map.getPitch(), bearing: map.getBearing() })
  }, [map, selected, onResult, withProfile, sheet, narrow])

  // -- chevrons du hors sentier, reposes a chaque zoom pour garder leur pas a l'ecran --
  useEffect(() => {
    const off = offtrailLines(selected)
    const place = () => put('offtrail-marks', chevronMarks(off, map.getZoom()))
    place()
    if (!off.features.length) return
    map.on('zoomend', place)
    return () => { map.off('zoomend', place) }
  }, [map, put, selected])

  // -- point survole sur le profil : la carte s'abonne, rien d'autre n'est redessine --
  useEffect(() => {
    if (!selected) return
    const coords = coordsOf(selected)
    let marker: Marker | null = null
    const follow = () => {
      const i = hovered.get()
      if (i === null) {
        marker?.remove()
        marker = null
        return
      }
      const [lng, lat] = coords[Math.min(i, coords.length - 1)]
      if (marker) marker.setLngLat([lng, lat])
      else marker = markerOf(startIcon, 16, pin.edge, t('map.here')).setLngLat([lng, lat]).addTo(map)
    }
    const stop = hovered.subscribe(follow)
    return () => {
      stop()
      marker?.remove()
      hovered.set(null)
    }
  }, [map, selected])

  // -- zones utilisateur sur la carte --
  useEffect(() => {
    const features = (zones ?? [])
      .filter(z => z.active && z.geojson)
      .map(z => {
        const geo = z.geojson as Record<string, unknown>
        return {
          type: 'Feature' as const,
          geometry: (geo.geometry || geo) as GeoJSON.Geometry,
          properties: {
            id: z.id,
            name: z.name,
            zone_type: z.zone_type,
            color: zone[z.zone_type as ZoneType] ?? zone.custom,
          },
        }
      })

    put('user-zones', { type: 'FeatureCollection', features })
  }, [put, zones])

  // -- dessin d'une zone --
  useEffect(() => {
    if (!drawing) return
    let stop = () => {}
    let left = false
    import('../map/draw').then(({ startDrawing }) => {
      if (left) return
      stop = startDrawing(map, drawnZone => setDisplay({ drawnZone, drawing: false }))
    }).catch(() => setDisplay({ drawing: false }))
    return () => {
      left = true
      stop()
    }
  }, [map, drawing, setDisplay])

  return null
}

// passage sous le doigt : le plus court de ceux qui couvrent le point du trace le plus proche
function passageAt(map: Map, route: RouteFeature, at: { x: number; y: number }): number | null {
  const km = kmAlong(route)
  let best = Infinity, near = 0
  coordsOf(route).forEach((c, i) => {
    const q = map.project([c[0], c[1]]), d = Math.hypot(q.x - at.x, q.y - at.y)
    if (d < best) [best, near] = [d, km[i]]
  })
  let found: number | null = null, size = Infinity
  passagesOf(route.properties).forEach((p, i) => {
    if (near >= p.from - 1e-3 && near <= p.to + 1e-3 && p.to - p.from < size) [found, size] = [i, p.to - p.from]
  })
  return found
}
