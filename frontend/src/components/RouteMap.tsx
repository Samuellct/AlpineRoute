// carte principale
import { lazy, Suspense, useEffect, useRef, useCallback, useState } from 'react'
import * as maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
// v6 : le bundler ne retrouve pas le worker tout seul, faut lui donner l'url
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url'
import { useCalc, useDisplay, useRequest } from '../state/context'
import { t } from '../i18n'
import { emptyStyle, useBasemap, useShownBasemap } from '../map/useBasemap'
import { useCovered } from '../map/useCoverage'
import { addPmtilesProtocol } from '../map/pmtiles'
import { markerOf } from '../map/marker'
import { useMapFiles } from '../state/queries'
import type { MarkerPoint } from '../types'
import { useNarrow } from '../hooks/useNarrow'
import { end as endIcon, start as startIcon } from '../design/icons.json'
import { marker as pin } from '../design/lines.gen.json'

// le trace se dessine une fois la carte a l'ecran
const RouteLines = lazy(() => import('./RouteLines'))
// credits : rien a crediter avant le premier fond
const Attribution = lazy(() => import('./Attribution'))
const Controls = lazy(() => import('./Controls'))
const Layers = lazy(() => import('./Layers'))
const MapOverlays = lazy(() => import('./MapOverlays'))

maplibregl.setWorkerUrl(workerUrl)
addPmtilesProtocol()

// position par defaut
const CENTER: [number, number] = [6.87, 45.88]
const ZOOM = 13

// ce que la saisie laisse voir de la carte
const around = (w: number, h: number) => h < 640 ? 40 : w <= 760 ? { top: 400, bottom: 60, left: 36, right: 72 } : { top: 60, bottom: 60, left: 350, right: 90 }

// points deja connus (lien, rechargement) : la carte s'ouvre dessus
function startView(a: MarkerPoint | null, b: MarkerPoint | null): Partial<maplibregl.MapOptions> {
  if (a && b) return { bounds: new maplibregl.LngLatBounds(a, a).extend(b), fitBoundsOptions: { padding: around(innerWidth, innerHeight), maxZoom: 15 } }
  return { center: a ?? b ?? CENTER, zoom: ZOOM }
}

// onCancel : un geste attend sur la carte, echap ou le bouton l'abandonne
function MapNotice({ lines, onCancel }: { lines: string[]; onCancel: (() => void) | null }) {
  useEffect(() => {
    if (!onCancel) return
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') onCancel() }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [onCancel])
  if (!lines.length) return null
  return (
    <div className="map-note surface">
      <div role="status">{lines.map(l => <div key={l}>{l}</div>)}</div>
      {onCancel && <button type="button" className="btn" onClick={onCancel}>{t('common.cancel')}</button>}
    </div>
  )
}

export default function RouteMap() {
  const [request, setRequest] = useRequest()
  const [{ result }] = useCalc()
  const [display, setDisplay] = useDisplay()
  const files = useMapFiles()
  const relief = files?.relief
  const { basemap, is3D, overlays, drawing } = display
  const narrow = useNarrow()
  const containerRef = useRef<HTMLDivElement>(null)
  const mapRef = useRef<maplibregl.Map | null>(null)
  // la carte passe dans le state au load : les effets se relancent quand elle est prete
  const [map, setMap] = useState<maplibregl.Map | null>(null)
  const startMarkerRef = useRef<maplibregl.Marker | null>(null)
  const endMarkerRef = useRef<maplibregl.Marker | null>(null)

  // pour lire l'etat du moment dans les callbacks de la carte
  const now = useRef({ request, display })
  useEffect(() => { now.current = { request, display } })

  // -- init map --
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: emptyStyle,
      attributionControl: false,    // les credits sont dans Attribution, ils suivent le fond
      ...startView(request.start, request.end),
      pitch: 0,
      maxPitch: 75,
      locale: { 'Map.Title': t('map.title') },
    })

    map.addControl(new maplibregl.ScaleControl(), 'bottom-left')

    // un clic pose le point qui manque ; sur un trace, c'est RouteLines qui repond
    map.on('click', e => {
      const { request, display } = now.current
      if (display.drawing || display.drawnZone) return
      const point = { lng: e.lngLat.lng, lat: e.lngLat.lat }
      if (display.placing) {
        setRequest({ [display.placing]: point })
        return setDisplay({ placing: null })
      }
      // une trace de la bibliotheque sous le doigt : sa fiche s'ouvre, aucun point ne se pose
      if (map.getLayer('overlay-traces-halo') && map.queryRenderedFeatures(e.point, { layers: ['overlay-traces-halo'] }).length) return
      if (!request.start) return setRequest({ start: point })
      if (!request.end) return setRequest({ end: point })
    })

    map.on('load', () => setMap(map))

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

  // lieu choisi dans la recherche : il peut etre loin de la vue
  const { start, end } = request
  const searched = useRef(start?.name || end?.name ? [start, end] : null)
  useEffect(() => {
    if (!map) return
    const fresh = [start, end].filter(p => p?.name && !searched.current?.includes(p))
    searched.current = [start, end]
    if (!fresh.length) return
    const box = new maplibregl.LngLatBounds()
    for (const p of [start, end]) if (p) box.extend(p)
    const { clientWidth, clientHeight } = map.getContainer()
    map.fitBounds(box, { padding: around(clientWidth, clientHeight), maxZoom: 14, duration: 400 })
  }, [map, start, end])

  const shownBasemap = useShownBasemap(map, basemap, files)
  useBasemap(map, shownBasemap, files, overlays.includes('trails'))
  const onRelief = useCovered(map, relief?.bounds)

  // -- calques --
  // le code des calques arrive avec le premier calque demande, et reste ensuite pour les retirer
  const [layersUsed, setLayersUsed] = useState(false)
  if ((is3D || overlays.some(o => o !== 'trails')) && !layersUsed) setLayersUsed(true)

  // helper pour creer/deplacer un marker
  const upsertMarker = useCallback((
    ref: React.RefObject<maplibregl.Marker | null>,
    point: MarkerPoint | null,
    kind: 'start' | 'end',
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
    const marker = markerOf(kind === 'start' ? startIcon : endIcon, 26, pin[kind], t(kind === 'start' ? 'form.start' : 'form.end'), { draggable: true }).setLngLat(point).addTo(map)
    marker.getElement().style.cursor = 'grab'
    marker.on('dragend', () => {
      const { lng, lat } = marker.getLngLat()
      onDragEnd({ lng, lat })
    })
    ref.current = marker
  }, [])

  useEffect(() => {
    upsertMarker(startMarkerRef, request.start, 'start', start => setRequest({ start }))
  }, [request.start, upsertMarker, setRequest])

  useEffect(() => {
    upsertMarker(endMarkerRef, request.end, 'end', end => setRequest({ end }))
  }, [request.end, upsertMarker, setRequest])

  const giveUp = useCallback(() => setDisplay({ placing: null, drawing: false }), [setDisplay])

  return (
    <>
      <div ref={containerRef} className="map-box" />
      <MapNotice lines={[
        ...(display.placing ? [t(display.placing === 'start' ? 'map.placeStart' : 'map.placeEnd')] : []),
        ...(drawing ? [t('zone.drawHint')] : []),
        ...(basemap === 'osm' && shownBasemap === 'plan' ? [t('map.outside')] : []),
        ...(is3D && !onRelief ? [t('map.noRelief')] : []),
      ]} onCancel={display.placing || drawing ? giveUp : null} />
      {map && <Suspense><RouteLines map={map} /></Suspense>}
      {map && (narrow || display.panel !== 'settings') && <Suspense><Controls map={map} relief={!!relief} /></Suspense>}
      {layersUsed && <Suspense><MapOverlays map={map} overlays={overlays} result={result} relief={is3D ? relief ?? undefined : undefined} /></Suspense>}
      {shownBasemap && <Suspense><Attribution shown={shownBasemap} /></Suspense>}
      {display.panel === 'layers' && <Suspense><Layers shown={shownBasemap} /></Suspense>}
    </>
  )
}
