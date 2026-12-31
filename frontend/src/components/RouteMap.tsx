// carte principale
import { useEffect, useRef, useCallback, useState } from 'react'
import * as maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
// v6 : le bundler ne retrouve pas le worker tout seul, faut lui donner l'url
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url'
import { useCalc, useDisplay, useRequest } from '../state/context'
import { selectedIndex } from '../state/display'
import { t } from '../i18n'
import { useCovered } from '../map/useCoverage'
import { addPmtilesProtocol, pmtilesUrl } from '../map/pmtiles'
import { useMapFiles, useZones } from '../state/queries'
import { hovered } from '../state/store'
import { addRouteLayers } from '../map/routeLayers'
import { coordsOf, getSelectedRoute } from '../types'
import { drawnLines, steepLines } from '../steep'
import { altitudeStops } from '../altitude'
import { MT_KEY } from '../maptiler'
import type { BasemapId, MarkerPoint, RouteFeature, ShownResult, ZoneType } from '../types'
import { useSlopesOverlay, useGlaciersOverlay, useCostOverlay, useAlpineRoutesOverlay, useSegmentsOverlay, useAltitudeOverlay } from '../hooks/useOverlays'
import Attribution from './Attribution'
import BasemapSelector from './BasemapSelector'
import Legend from './Legend'

maplibregl.setWorkerUrl(workerUrl)
addPmtilesProtocol()

// position par defaut
const CENTER: [number, number] = [6.87, 45.88]
const ZOOM = 13

// URLs basemaps -- IGN WMTS (France) + MapTiler (global)
const BASEMAP_URLS: Record<BasemapId, string> = {
  plan: 'https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2&STYLE=normal&FORMAT=image/png&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}',
  satellite: 'https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=ORTHOIMAGERY.ORTHOPHOTOS&STYLE=normal&FORMAT=image/jpeg&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}',
  'topo-global': `https://api.maptiler.com/maps/topo-v2/256/{z}/{x}/{y}.png?key=${MT_KEY}`,
  'satellite-global': `https://api.maptiler.com/maps/satellite/256/{z}/{x}/{y}.jpg?key=${MT_KEY}`,
}

// couleurs zones par type
const ZONE_COLORS: Record<ZoneType, string> = {
  crevasse: '#3b82f6',
  serac: '#8b5cf6',
  cornice: '#06b6d4',
  rockfall: '#f59e0b',
  forbidden: '#ef4444',
  custom: '#6b7280',
}

// la carte n'a pas besoin du z (et un z null n'est pas une position GeoJSON valide)
function to2D(f: RouteFeature): GeoJSON.Feature<GeoJSON.LineString> {
  return {
    ...f,
    geometry: { type: 'LineString', coordinates: coordsOf(f).map(c => [c[0], c[1]]) },
  }
}

// points deja connus (lien, rechargement) : la carte s'ouvre dessus
function startView(a: MarkerPoint | null, b: MarkerPoint | null): Partial<maplibregl.MapOptions> {
  if (a && b) return { bounds: new maplibregl.LngLatBounds(a, a).extend(b), fitBoundsOptions: { padding: 120, maxZoom: 15 } }
  return { center: a ?? b ?? CENTER, zoom: ZOOM }
}

export default function RouteMap() {
  const [request, setRequest] = useRequest()
  const [{ result }] = useCalc()
  const [display, setDisplay] = useDisplay()
  const { data: zones } = useZones()
  const relief = useMapFiles()?.relief
  const { basemap, is3D, overlays, drawing } = display
  const index = selectedIndex(display, result)
  const selected = getSelectedRoute(result, index)
  const containerRef = useRef<HTMLDivElement>(null)
  const mapRef = useRef<maplibregl.Map | null>(null)
  // la carte passe dans le state au load : les effets se relancent quand elle est prete
  const [map, setMap] = useState<maplibregl.Map | null>(null)
  const startMarkerRef = useRef<maplibregl.Marker | null>(null)
  const endMarkerRef = useRef<maplibregl.Marker | null>(null)

  const fittedRef = useRef<ShownResult | null>(null)

  // pour lire l'etat du moment dans les callbacks de la carte
  const now = useRef({ request, display, result })
  useEffect(() => { now.current = { request, display, result } })

  // -- init map --
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: {
        version: 8,
        name: 'AlpineRoute',
        sources: {
          'basemap': {
            type: 'raster',
            tiles: [BASEMAP_URLS[basemap]],
            tileSize: 256,
            maxzoom: 18,
          },
        },
        layers: [{
          id: 'basemap-layer',
          type: 'raster',
          source: 'basemap',
          minzoom: 0,
          maxzoom: 18,
        }],
      },
      attributionControl: false,    // les credits sont dans Attribution, ils suivent le fond
      ...startView(request.start, request.end),
      pitch: 0,
      bearing: -20,
      maxPitch: 75,
    })

    map.addControl(new maplibregl.NavigationControl({
      visualizePitch: true,
    }), 'top-right')
    map.addControl(new maplibregl.ScaleControl(), 'bottom-left')

    // click -> place markers (guard: pas pendant le dessin)
    map.on('click', (e) => {
      const { request, display } = now.current
      if (display.drawing) return
      const point = { lng: e.lngLat.lng, lat: e.lngLat.lat }
      if (!request.start) setRequest({ start: point })
      else if (!request.end) setRequest({ end: point })
    })

    // sources et layers au load
    map.on('load', () => {
      addRouteLayers(map)

      // clic sur route alternative (grise ou hors profil)
      for (const layer of ['alt-routes-line', 'oop-routes-line']) {
        map.on('click', layer, (e) => {
          if (!e.features?.length) return
          const props = e.features[0].properties
          const of = now.current.result
          if (of && props.rank != null) setDisplay({ selected: { of, index: props.rank - 1 } })
        })
        map.on('mouseenter', layer, () => {
          map.getCanvas().style.cursor = 'pointer'
        })
        map.on('mouseleave', layer, () => {
          map.getCanvas().style.cursor = ''
        })
      }

      setMap(map)
    })

    mapRef.current = map
    // pour les tests playwright, jamais dans le build de prod
    if (import.meta.env.DEV || import.meta.env.MODE === 'e2e') (window as unknown as { __map?: maplibregl.Map }).__map = map

    return () => {
      map.remove()
      mapRef.current = null
      // partis avec la carte : le prochain montage les recree
      startMarkerRef.current = endMarkerRef.current = null
      setMap(null)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // -- basemap swap --
  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    const src = map.getSource('basemap') as maplibregl.RasterTileSource | undefined
    if (src) {
      src.setTiles([BASEMAP_URLS[basemap]])
    }
  }, [basemap])

  const onRelief = useCovered(map, relief?.bounds)

  // -- relief 3D : charge a la premiere demande, a sa vraie hauteur --
  useEffect(() => {
    if (!map || !relief || !is3D) return
    if (!map.getSource('relief')) {
      map.addSource('relief', { type: 'raster-dem', url: pmtilesUrl(relief.url), tileSize: 512, encoding: 'mapbox' })
    }
    map.setTerrain({ source: 'relief', exaggeration: 1 })
    map.easeTo({ pitch: 60, duration: 500 })
    return () => {
      map.setTerrain(null)
      map.easeTo({ pitch: 0, duration: 500 })
    }
  }, [map, relief, is3D])

  // -- calques --
  useSlopesOverlay(map, overlays)
  useGlaciersOverlay(map, overlays)
  useCostOverlay(map, overlays, result)
  useAlpineRoutesOverlay(map, overlays)
  useSegmentsOverlay(map, overlays)
  useAltitudeOverlay(map, overlays, result)

  // helper pour creer/deplacer un marker
  const upsertMarker = useCallback((
    ref: React.RefObject<maplibregl.Marker | null>,
    point: MarkerPoint | null,
    color: string,
    onDragEnd: (p: MarkerPoint) => void,
  ) => {
    const map = mapRef.current
    if (!map) return
    if (!point) {
      ref.current?.remove()
      ref.current = null
      return
    }
    if (ref.current) {
      ref.current.setLngLat(point)
      return
    }
    const marker = new maplibregl.Marker({ color, draggable: true }).setLngLat(point).addTo(map)
    marker.on('dragend', () => {
      const { lng, lat } = marker.getLngLat()
      onDragEnd({ lng, lat })
    })
    ref.current = marker
  }, [])

  useEffect(() => {
    upsertMarker(startMarkerRef, request.start, '#22c55e', start => setRequest({ start }))
  }, [request.start, upsertMarker, setRequest])

  useEffect(() => {
    upsertMarker(endMarkerRef, request.end, '#ef4444', end => setRequest({ end }))
  }, [request.end, upsertMarker, setRequest])

  // -- affiche la route + alternatives --
  useEffect(() => {
    if (!map) return

    const routeSrc = map.getSource('route') as maplibregl.GeoJSONSource | undefined
    const altSrc = map.getSource('alt-routes') as maplibregl.GeoJSONSource | undefined
    const oopSrc = map.getSource('oop-routes') as maplibregl.GeoJSONSource | undefined
    const steepSrc = map.getSource('steep') as maplibregl.GeoJSONSource | undefined
    const drawnSrc = map.getSource('drawn') as maplibregl.GeoJSONSource | undefined
    if (!routeSrc || !altSrc || !oopSrc || !steepSrc || !drawnSrc) return

    steepSrc.setData(steepLines(selected))
    drawnSrc.setData(drawnLines(selected))
    if (!result || !selected) {
      routeSrc.setData({ type: 'FeatureCollection', features: [] })
      altSrc.setData({ type: 'FeatureCollection', features: [] })
      oopSrc.setData({ type: 'FeatureCollection', features: [] })
      return
    }

    const allRoutes = (result.routes || [result.route]).filter((r): r is RouteFeature => r != null)
    const isOop = (r: RouteFeature) => (r.properties.out_of_profile?.length ?? 0) > 0

    // route selectionnee dans le profil -> source 'route'
    routeSrc.setData({ type: 'FeatureCollection', features: isOop(selected) ? [] : [to2D(selected)] })

    // routes alternatives dans le profil -> 'alt-routes' (gris)
    const altFeatures = allRoutes.filter((r, i) => i !== index && !isOop(r))
    altSrc.setData({ type: 'FeatureCollection', features: altFeatures.map(to2D) })

    // hors profil -> 'oop-routes' (pointilles orange, plus epais si selectionne)
    const oopFeatures = allRoutes.filter(isOop).map(r => {
      const f = to2D(r)
      f.properties = { ...f.properties, selected: r === selected }
      return f
    })
    oopSrc.setData({ type: 'FeatureCollection', features: oopFeatures })

    // zoom sur toutes les routes, a l'arrivee d'un resultat seulement
    if (fittedRef.current === result) return
    fittedRef.current = result
    map.resize() // le profil vient de prendre le bas de l'ecran
    const allCoords = allRoutes.flatMap(r => coordsOf(r))
    if (allCoords.length > 0) {
      const bounds = allCoords.reduce(
        (b, c) => b.extend([c[0], c[1]]),
        new maplibregl.LngLatBounds([allCoords[0][0], allCoords[0][1]], [allCoords[0][0], allCoords[0][1]]),
      )
      map.fitBounds(bounds, { padding: 80, pitch: now.current.display.is3D ? 60 : 0 })
    }
  }, [map, result, selected, index])

  // -- altitude le long du trace, sur demande --
  const showAltitude = overlays.includes('track-altitude')
  useEffect(() => {
    if (!map) return
    const gradient: maplibregl.ExpressionSpecification | undefined = showAltitude && selected
      ? ['interpolate', ['linear'], ['line-progress'], ...altitudeStops(coordsOf(selected)).flat()]
      : undefined
    map.setPaintProperty('route-line', 'line-gradient', gradient)
  }, [map, showAltitude, selected])

  // -- point survole sur le profil : la carte s'abonne, rien d'autre n'est redessine --
  useEffect(() => {
    if (!map || !selected) return
    const coords = coordsOf(selected)
    let marker: maplibregl.Marker | null = null
    const follow = () => {
      const i = hovered.get()
      if (i === null) {
        marker?.remove()
        marker = null
        return
      }
      const [lng, lat] = coords[Math.min(i, coords.length - 1)]
      if (marker) marker.setLngLat([lng, lat])
      else marker = new maplibregl.Marker({ color: '#facc15' }).setLngLat([lng, lat]).addTo(map)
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
    if (!map) return
    const src = map.getSource('user-zones') as maplibregl.GeoJSONSource | undefined
    if (!src) return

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
            color: ZONE_COLORS[z.zone_type as ZoneType] ?? '#6b7280',
          },
        }
      })

    src.setData({ type: 'FeatureCollection', features })
  }, [map, zones])

  // -- dessin d'une zone --
  useEffect(() => {
    const map = mapRef.current
    if (!map || !drawing) return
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
  }, [drawing, setDisplay])

  return (
    <div className="w-full h-full relative">
      <div ref={containerRef} className="w-full h-full" />
      {is3D && !onRelief && (
        <div role="status" className="absolute top-3 left-1/2 -translate-x-1/2 z-10 rounded bg-gray-900/90 px-3 py-1.5 text-xs text-white shadow">
          {t('map.noRelief')}
        </div>
      )}
      <BasemapSelector />
      <Legend />
      <Attribution />
    </div>
  )
}
