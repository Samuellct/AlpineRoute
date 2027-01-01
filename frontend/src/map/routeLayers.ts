// couches de l'itineraire et des zones, vides au depart. Une couche par nature de troncon
import type * as maplibregl from 'maplibre-gl'
import { dash, route, width } from '../design/lines.gen.json'
import { addChevrons } from './chevrons'

const EMPTY = { type: 'FeatureCollection' as const, features: [] }
export const ROUTE_SOURCES = ['alt-routes', 'coarse', 'picked', 'route', 'offtrail-marks', 'drawn', 'steep', 'avoided'] as const

type Paint = maplibregl.LineLayerSpecification['paint']
const ROUND = { 'line-join': 'round', 'line-cap': 'round' } as const

export function addRouteLayers(map: maplibregl.Map) {
  for (const id of [...ROUTE_SOURCES, 'user-zones']) map.addSource(id, { type: 'geojson', data: EMPTY })
  addChevrons(map)

  const line = (id: string, source: string, paint: Paint, kinds?: string[]) => map.addLayer({
    id, type: 'line', source, layout: paint!['line-dasharray'] ? {} : ROUND, paint,
    ...(kinds && { filter: ['in', ['get', 'kind'], ['literal', kinds]] as maplibregl.ExpressionSpecification }),
  })
  // large et invisible : le doigt n'a pas a viser le trait
  const touch = (id: string, source: string) => line(id, source, { 'line-width': 24, 'line-opacity': 0 })

  line('alt-routes-halo', 'alt-routes', { 'line-color': route.halo, 'line-width': width.otherHalo })
  line('alt-routes-line', 'alt-routes', { 'line-color': route.other, 'line-width': width.other })
  touch('alt-routes-touch', 'alt-routes')

  line('coarse-line', 'coarse', { 'line-color': route.coarse, 'line-width': width.coarse, 'line-opacity': 0.5 })
  line('picked-line', 'picked', { 'line-color': route.picked, 'line-width': width.picked, 'line-opacity': 0.45 })
  line('route-halo', 'route', { 'line-color': route.halo, 'line-width': width.routeHalo })
  line('route-line', 'route', { 'line-color': route.line, 'line-width': width.route }, ['trail', 'road'])
  line('route-gpx', 'route', { 'line-color': route.line, 'line-width': width.route, 'line-dasharray': dash.gpx }, ['gpx'])
  line('route-ferrata', 'route', { 'line-color': route.line, 'line-width': width.route, 'line-dasharray': dash.ferrata }, ['via_ferrata'])
  // hors sentier calcule : des chevrons. Tirets et points fins sont deja des sentiers sur les fonds
  map.addLayer({
    id: 'offtrail-line', type: 'symbol', source: 'offtrail-marks',
    layout: {
      'icon-image': 'chevron', 'icon-rotate': ['get', 'turn'], 'icon-rotation-alignment': 'map',
      'icon-allow-overlap': true, 'icon-ignore-placement': true,
    },
  })
  // partie dessinee, pas relevee : double trait
  line('drawn-base', 'drawn', { 'line-color': route.line, 'line-width': width.route })
  line('drawn-line', 'drawn', { 'line-color': route.halo, 'line-width': width.core })

  // bouts francs : ronds, ils mangeraient le trait bleu entre deux ressauts proches
  map.addLayer({ id: 'steep-halo', type: 'line', source: 'steep', paint: { 'line-color': route.halo, 'line-width': width.steepHalo } })
  line('steep-line', 'steep', { 'line-color': ['get', 'color'], 'line-width': width.steep })
  // pointille blanc au centre : en noir et blanc, l'orange a le meme gris que le bleu
  line('steep-core', 'steep', { 'line-color': route.halo, 'line-width': width.steepCore, 'line-dasharray': dash.steep })
  line('avoided-halo', 'avoided', { 'line-color': route.halo, 'line-width': width.steepHalo })
  line('avoided-line', 'avoided', { 'line-color': route.avoided, 'line-width': width.route, 'line-dasharray': dash.avoided })
  touch('route-touch', 'route')

  map.addLayer({ id: 'zones-fill', type: 'fill', source: 'user-zones', paint: { 'fill-color': ['get', 'color'], 'fill-opacity': 0.25 } })
  line('zones-outline', 'user-zones', { 'line-color': ['get', 'color'], 'line-width': 2, 'line-dasharray': dash.zone, 'line-opacity': 0.7 })
}
