// couches de l'itineraire et des zones, vides au depart
import type * as maplibregl from 'maplibre-gl'
import { dash, route, width } from '../design/tokens.json'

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

  // -- itineraires hors profil : pointilles orange --
  map.addSource('oop-routes', {
    type: 'geojson',
    data: { type: 'FeatureCollection', features: [] },
  })
  map.addLayer({
    id: 'oop-routes-line',
    type: 'line',
    source: 'oop-routes',
    paint: {
      'line-color': route.beyond,
      'line-width': ['case', ['boolean', ['get', 'selected'], false], width.route + 0.5, width.other],
      'line-dasharray': dash.beyond,
      'line-opacity': 0.9,
    },
  })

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

  // -- partie dessinee, pas relevee : le bleu passe en pointille --
  map.addSource('drawn', {
    type: 'geojson',
    data: { type: 'FeatureCollection', features: [] },
  })
  map.addLayer({
    id: 'drawn-line',
    type: 'line',
    source: 'drawn',
    paint: { 'line-color': route.halo, 'line-width': width.route + 0.5, 'line-dasharray': dash.drawn },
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
