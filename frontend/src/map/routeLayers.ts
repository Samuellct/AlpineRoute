// couches de l'itineraire et des zones, vides au depart
import type * as maplibregl from 'maplibre-gl'
import { dash, route, width } from '../design/lines.gen.json'
import { addChevrons } from './chevrons'

export function addRouteLayers(map: maplibregl.Map) {
  // -- routes alternatives (en dessous) --
  map.addSource('alt-routes', {
    type: 'geojson',
    data: { type: 'FeatureCollection', features: [] },
  })
  map.addLayer({
    id: 'alt-routes-halo',
    type: 'line',
    source: 'alt-routes',
    paint: {
      'line-color': route.otherHalo,
      'line-width': width.otherHalo,
      'line-opacity': 0.15,
    },
  })
  map.addLayer({
    id: 'alt-routes-line',
    type: 'line',
    source: 'alt-routes',
    paint: {
      'line-color': route.other,
      'line-width': width.other,
      'line-opacity': 0.5,
    },
  })

  // -- itineraires hors profil : double trait sombre --
  map.addSource('oop-routes', {
    type: 'geojson',
    data: { type: 'FeatureCollection', features: [] },
  })
  const beyond = (id: string, color: string, on: number, off: number) => map.addLayer({
    id, type: 'line', source: 'oop-routes',
    paint: { 'line-color': color, 'line-width': ['case', ['boolean', ['get', 'selected'], false], on, off] },
  })
  beyond('oop-routes-halo', route.halo, width.routeHalo, width.otherHalo)
  beyond('oop-routes-line', route.beyond, width.route + 0.5, width.other)
  beyond('oop-routes-core', route.halo, width.core, width.core * 0.7)

  // -- route principale --
  map.addSource('route', {
    type: 'geojson',
    data: { type: 'FeatureCollection', features: [] },
    lineMetrics: true,
  })
  map.addLayer({
    id: 'route-halo',
    type: 'line',
    source: 'route',
    paint: {
      'line-color': route.halo,
      'line-width': width.routeHalo,
      'line-opacity': 0.9,
    },
  })
  map.addLayer({
    id: 'route-line',
    type: 'line',
    source: 'route',
    paint: {
      'line-color': route.line,
      'line-width': width.route,
    },
  })

  // -- hors sentier calcule : des chevrons. Tirets et points sont deja des sentiers sur le plan IGN et le fond OSM --
  addChevrons(map)
  map.addSource('offtrail', {
    type: 'geojson',
    data: { type: 'FeatureCollection', features: [] },
  })
  // lisere blanc dessous, les pointes seules se perdent sur le glacier
  map.addLayer({
    id: 'offtrail-halo',
    type: 'line',
    source: 'offtrail',
    layout: { 'line-join': 'round', 'line-cap': 'round' },
    paint: { 'line-color': route.halo, 'line-width': width.routeHalo },
  })
  map.addSource('offtrail-marks', {
    type: 'geojson',
    data: { type: 'FeatureCollection', features: [] },
  })
  map.addLayer({
    id: 'offtrail-line',
    type: 'symbol',
    source: 'offtrail-marks',
    layout: {
      'icon-image': ['get', 'pattern'], 'icon-rotate': ['get', 'turn'], 'icon-rotation-alignment': 'map',
      'icon-allow-overlap': true, 'icon-ignore-placement': true,
    },
  })

  // -- partie dessinee, pas relevee : double trait --
  map.addSource('drawn', {
    type: 'geojson',
    data: { type: 'FeatureCollection', features: [] },
  })
  map.addLayer({
    id: 'drawn-line',
    type: 'line',
    source: 'drawn',
    paint: { 'line-color': route.halo, 'line-width': width.core },
  })

  // -- passages raides : par-dessus la trace, plus larges --
  map.addSource('steep', {
    type: 'geojson',
    data: { type: 'FeatureCollection', features: [] },
  })
  map.addLayer({
    id: 'steep-halo',
    type: 'line',
    source: 'steep',
    layout: { 'line-cap': 'round' },
    paint: { 'line-color': route.halo, 'line-width': width.steepHalo },
  })
  map.addLayer({
    id: 'steep-line',
    type: 'line',
    source: 'steep',
    layout: { 'line-cap': 'round' },
    paint: { 'line-color': ['get', 'color'], 'line-width': width.steep },
  })

  // -- zones utilisateur --
  map.addSource('user-zones', {
    type: 'geojson',
    data: { type: 'FeatureCollection', features: [] },
  })
  map.addLayer({
    id: 'zones-fill',
    type: 'fill',
    source: 'user-zones',
    paint: {
      'fill-color': ['get', 'color'],
      'fill-opacity': 0.25,
    },
  })
  map.addLayer({
    id: 'zones-outline',
    type: 'line',
    source: 'user-zones',
    paint: {
      'line-color': ['get', 'color'],
      'line-width': 2,
      'line-dasharray': dash.zone,
      'line-opacity': 0.7,
    },
  })
}
