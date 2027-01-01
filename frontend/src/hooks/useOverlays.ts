// hooks overlay pour RouteMap
import { useEffect, useRef } from 'react'
import * as maplibregl from 'maplibre-gl'
import { dash, overlay, route } from '../design/lines.gen.json'
import { fetchGlaciers, fetchJobLayer } from '../api'
import { t } from '../i18n'
import { formatDate } from '../format'
import { loadTraces } from '../state/queries'
import type { DevLayer, OverlayId, ShownResult } from '../types'

const SLOPES_OVERLAY_URL = 'https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=GEOGRAPHICALGRIDSYSTEMS.SLOPES.MOUNTAIN&STYLE=normal&FORMAT=image/png&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}'

// contenu de popup en noeuds dom : les noms viennent des gpx, jamais de html
function popupContent(title: string, lines: string[]): HTMLElement {
  const root = document.createElement('div')
  root.className = 'text-xs'
  const parts = lines.filter(Boolean)
  if (title) {
    const b = document.createElement('b')
    b.textContent = title
    root.appendChild(b)
  }
  parts.forEach((txt, i) => {
    if (title || i > 0) root.appendChild(document.createElement('br'))
    root.appendChild(document.createTextNode(txt))
  })
  return root
}

// -- pentes IGN raster --
export function useSlopesOverlay(
  map: maplibregl.Map | null,
  overlays: OverlayId[],
) {
  useEffect(() => {
    if (!map) return

    const srcId = 'overlay-slopes'
    const layerId = 'overlay-slopes-layer'
    const active = overlays.includes('slopes')

    if (active) {
      if (!map.getSource(srcId)) {
        map.addSource(srcId, {
          type: 'raster',
          tiles: [SLOPES_OVERLAY_URL],
          tileSize: 256,
          maxzoom: 18,
        })
      }
      if (!map.getLayer(layerId)) {
        const beforeLayer = map.getLayer('alt-routes-halo') ? 'alt-routes-halo' : undefined
        map.addLayer({
          id: layerId,
          type: 'raster',
          source: srcId,
          paint: { 'raster-opacity': 0.5 },
        }, beforeLayer)
      }
    } else {
      if (map.getLayer(layerId)) map.removeLayer(layerId)
      if (map.getSource(srcId)) map.removeSource(srcId)
    }
  }, [map, overlays])
}

// -- glaciers GeoJSON avec debounce moveend --
export function useGlaciersOverlay(
  map: maplibregl.Map | null,
  overlays: OverlayId[],
) {
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    if (!map) return

    const active = overlays.includes('glaciers')
    const srcId = 'overlay-glaciers'
    const fillId = 'overlay-glaciers-fill'
    const lineId = 'overlay-glaciers-line'

    if (!active) {
      if (map.getLayer(fillId)) map.removeLayer(fillId)
      if (map.getLayer(lineId)) map.removeLayer(lineId)
      if (map.getSource(srcId)) map.removeSource(srcId)
      return
    }

    // init source vide
    if (!map.getSource(srcId)) {
      map.addSource(srcId, {
        type: 'geojson',
        data: { type: 'FeatureCollection', features: [] },
      })
    }
    if (!map.getLayer(fillId)) {
      const before = map.getLayer('alt-routes-halo') ? 'alt-routes-halo' : undefined
      map.addLayer({
        id: fillId,
        type: 'fill',
        source: srcId,
        paint: { 'fill-color': overlay.glacier, 'fill-opacity': 0.3 },
      }, before)
    }
    if (!map.getLayer(lineId)) {
      map.addLayer({
        id: lineId,
        type: 'line',
        source: srcId,
        paint: { 'line-color': overlay.glacierEdge, 'line-width': 1.5, 'line-opacity': 0.7 },
      })
    }

    const loadGlaciers = () => {
      // 5 degres au plus cote serveur ; en vue inclinee l'horizon peut aller bien plus loin
      const b = map.getBounds(), c = map.getCenter()
      const bbox = [Math.max(b.getWest(), c.lng - 2.4), Math.max(b.getSouth(), c.lat - 2.4),
        Math.min(b.getEast(), c.lng + 2.4), Math.min(b.getNorth(), c.lat + 2.4)].join(',')
      fetchGlaciers(bbox)
        .then(geojson => {
          const src = map.getSource(srcId) as maplibregl.GeoJSONSource | undefined
          if (src) src.setData(geojson)
        })
        .catch(err => console.warn('glaciers fetch fail:', err))
    }

    loadGlaciers()

    // refresh sur moveend (debounce)
    const onMove = () => {
      if (timerRef.current) clearTimeout(timerRef.current)
      timerRef.current = setTimeout(loadGlaciers, 500)
    }
    map.on('moveend', onMove)

    return () => {
      map.off('moveend', onMove)
      if (timerRef.current) clearTimeout(timerRef.current)
    }
  }, [map, overlays])
}

// -- calques dev du calcul (cout, altitude) : png rattache au job --
function useJobLayerOverlay(
  map: maplibregl.Map | null,
  overlays: OverlayId[],
  routeResult: ShownResult | null,
  kind: DevLayer,
) {
  const urlRef = useRef<string | null>(null)
  const jobId = routeResult?.dev_layers?.includes(kind) ? routeResult.job_id : undefined

  useEffect(() => {
    if (!map) return

    const active = overlays.includes(kind)
    const srcId = `overlay-${kind}`
    const layerId = `overlay-${kind}-layer`

    if (!active || !jobId) {
      if (map.getLayer(layerId)) map.removeLayer(layerId)
      if (map.getSource(srcId)) map.removeSource(srcId)
      if (urlRef.current) {
        URL.revokeObjectURL(urlRef.current)
        urlRef.current = null
      }
      return
    }

    fetchJobLayer(jobId, kind)
      .then(data => {
        if (urlRef.current) URL.revokeObjectURL(urlRef.current)
        urlRef.current = data.imageUrl

        // remove ancien layer/source si existe
        if (map.getLayer(layerId)) map.removeLayer(layerId)
        if (map.getSource(srcId)) map.removeSource(srcId)

        const [sw, ne] = data.bounds
        map.addSource(srcId, {
          type: 'image',
          url: data.imageUrl,
          coordinates: [
            [sw[0], ne[1]],  // top-left
            [ne[0], ne[1]],  // top-right
            [ne[0], sw[1]],  // bottom-right
            [sw[0], sw[1]],  // bottom-left
          ],
        })

        const before = map.getLayer('alt-routes-halo') ? 'alt-routes-halo' : undefined
        map.addLayer({
          id: layerId,
          type: 'raster',
          source: srcId,
          paint: { 'raster-opacity': 0.6 },
        }, before)
      })
      .catch(err => console.warn(`${kind} layer fetch fail:`, err))

    return () => {
      if (urlRef.current) {
        URL.revokeObjectURL(urlRef.current)
        urlRef.current = null
      }
    }
  }, [map, overlays, jobId, kind])
}

export function useCostOverlay(map: maplibregl.Map | null, overlays: OverlayId[], routeResult: ShownResult | null) {
  useJobLayerOverlay(map, overlays, routeResult, 'cost')
}


// -- bibliotheque : courses et liaisons, un trait a elles, leur nom le long, leur fiche au survol ou au toucher --
const TRACE_LAYERS = ['overlay-traces-halo', 'overlay-traces-line', 'overlay-traces-drawn', 'overlay-traces-name']

// trop sinueuses pour un texte pose le long : le nom en trois points, maplibre garde ceux qui ont la place
const names = (f: GeoJSON.Feature): GeoJSON.Feature[] => {
  if (f.geometry.type !== 'LineString') return []
  const c = f.geometry.coordinates
  return [0.5, 0.2, 0.8].map(k => ({ type: 'Feature', properties: { title: f.properties?.title }, geometry: { type: 'Point', coordinates: c[Math.floor(k * (c.length - 1))] } }))
}

export function useTracesOverlay(map: maplibregl.Map | null, overlays: OverlayId[]) {
  const active = overlays.includes('alpine-routes')
  useEffect(() => {
    if (!map || !active) return
    const src = 'overlay-traces', before = map.getLayer('alt-routes-halo') ? 'alt-routes-halo' : undefined
    const [halo, line, drawn, name] = TRACE_LAYERS
    const round = { 'line-cap': 'round', 'line-join': 'round' } as const
    map.addSource(src, { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    map.addSource(`${src}-names`, { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    map.addLayer({ id: halo, type: 'line', source: src, layout: round, paint: { 'line-color': route.halo, 'line-width': 7 } }, before)
    map.addLayer({ id: line, type: 'line', source: src, layout: round, filter: ['==', ['get', 'origin'], 'recorded'], paint: { 'line-color': overlay.segment, 'line-width': 3.5 } }, before)
    map.addLayer({ id: drawn, type: 'line', source: src, filter: ['!=', ['get', 'origin'], 'recorded'], paint: { 'line-color': overlay.segment, 'line-width': 3.5, 'line-dasharray': dash.segment } }, before)
    map.addLayer({
      id: name, type: 'symbol', source: `${src}-names`,
      layout: { 'text-field': ['get', 'title'], 'text-font': ['NotoSans-Medium'], 'text-size': 12, 'text-max-width': 12, 'text-variable-anchor': ['left', 'right', 'top', 'bottom'], 'text-radial-offset': 0.8, 'text-justify': 'auto' },
      paint: { 'text-color': overlay.segment, 'text-halo-color': route.halo, 'text-halo-width': 1.8 },
    })
    let left = false
    loadTraces().then(data => {
      if (left) return
      const fill = (id: string, d: GeoJSON.FeatureCollection) => (map.getSource(id) as maplibregl.GeoJSONSource | undefined)?.setData(d)
      fill(src, data)
      fill(`${src}-names`, { type: 'FeatureCollection', features: data.features.flatMap(names) })
    })
      .catch(err => console.warn('traces fetch fail:', err))

    let popup: maplibregl.Popup | null = null
    const show = (e: maplibregl.MapMouseEvent & { features?: maplibregl.MapGeoJSONFeature[] }) => {
      const p = e.features?.[0]?.properties
      if (!p) return
      map.getCanvas().style.cursor = 'pointer'
      popup?.remove()
      popup = new maplibregl.Popup({ closeButton: false, offset: 10, maxWidth: '280px' }).setLngLat(e.lngLat).setDOMContent(popupContent(String(p.title ?? ''), [
        p.grade ? t('popup.grade', { grade: p.grade }) : '',
        t(p.origin === 'recorded' ? 'popup.recorded' : 'popup.drawn'),
        p.distance_m ? t('popup.distance', { km: (p.distance_m / 1000).toFixed(1).replace('.', ',') }) : '',
        p.dplus_m ? t('popup.climb', { m: Math.round(p.dplus_m) }) : '',
        p.notes ? String(p.notes) : '',
        p.source ? t('popup.source', { source: p.source }) : '',
        p.added ? t('popup.added', { date: formatDate(p.added) }) : '',
      ])).addTo(map)
    }
    const hide = () => {
      map.getCanvas().style.cursor = ''
      popup?.remove()
    }
    map.on('mouseenter', halo, show)
    map.on('click', halo, show)
    map.on('mouseleave', halo, hide)
    return () => {
      left = true
      map.off('mouseenter', halo, show)
      map.off('click', halo, show)
      map.off('mouseleave', halo, hide)
      hide()
      for (const id of TRACE_LAYERS) if (map.getLayer(id)) map.removeLayer(id)
      for (const id of [src, `${src}-names`]) if (map.getSource(id)) map.removeSource(id)
    }
  }, [map, active])
}


export function useAltitudeOverlay(map: maplibregl.Map | null, overlays: OverlayId[], routeResult: ShownResult | null) {
  useJobLayerOverlay(map, overlays, routeResult, 'altitude')
}
