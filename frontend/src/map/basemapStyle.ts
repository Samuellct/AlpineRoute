// style du fond OSM. Couches de backend/scripts/basemap.yml ; bleu, orange et rouge vifs restent a l'itineraire et aux alertes
import type { ExpressionSpecification, FilterSpecification, LayerSpecification } from 'maplibre-gl'
import { FERRATA, TRAILS, TRAILS_ZOOM } from './trails'

export const BASEMAP_SOURCE = 'osm'
export const SHADE_SOURCE = 'relief-shade'
export const PREFIX = 'osm-'

const c = {
  ground: '#fcfcfa', wood: '#dcead4', scrub: '#e9f1e1', grass: '#f4f8ee', rock: '#ececec', scree: '#f2f2f1', wetland: '#e2f0ec',
  residential: '#efedea', building: '#d2cec8',
  glacier: '#e6f4fd', glacierEdge: '#7fbfe6', water: '#97cdec', waterText: '#17648f',
  contour: '#b09a80', contourIce: '#74b7dd', contourOpacity: 0.65,
  shade: 0.22, shadeColor: '#4b5563', cliff: '#9ca3af',
  road: '#ffffff', roadEdge: '#b3aea6', main: '#fdeeb8', motorway: '#f5d58a', track: '#a08a6c',
  ink: '#2b2f36', halo: '#ffffff', peak: '#374151', hut: '#14532d',
}

const REGULAR = ['NotoSans-Regular'], MEDIUM = ['NotoSans-Medium'], ITALIC = ['NotoSans-Italic']

const zoom = (...stops: number[]): ExpressionSpecification => ['interpolate', ['exponential', 1.5], ['zoom'], ...stops] as unknown as ExpressionSpecification
const is = (key: string, ...values: (string | number)[]): FilterSpecification => ['in', ['get', key], ['literal', values]] as unknown as FilterSpecification
const all = (...f: unknown[]): FilterSpecification => ['all', ...f] as unknown as FilterSpecification

export function basemapLayers(hasRelief: boolean): LayerSpecification[] {
  const base = (id: string, layer: string) => ({ id: PREFIX + id, source: BASEMAP_SOURCE, 'source-layer': layer })
  const line = { 'line-join': 'round', 'line-cap': 'round' } as const
  const trails = TRAILS.map(({ color, dash, width }, sac): LayerSpecification => ({
    ...base(`trail-${sac}`, 'way'), type: 'line', minzoom: sac ? 11 : TRAILS_ZOOM,
    filter: all(is('class', 'path'), sac ? ['==', ['get', 'sac'], sac] : ['!', ['has', 'sac']]),
    layout: { 'line-join': 'round', 'line-cap': dash ? 'butt' : 'round' },
    paint: {
      'line-color': color,
      'line-width': zoom(11, 0.7 * width, 14, 1.3 * width, 17, 2.6 * width),
      'line-opacity': ['case', ['has', 'closed'], 0.4, ['has', 'faint'], 0.75, 1],
      ...(dash && { 'line-dasharray': dash }),
    },
  }))
  const contour = (id: string, minzoom: number, filter: FilterSpecification): LayerSpecification => ({
    ...base(id, 'contour'), type: 'line', minzoom, filter,
    paint: {
      'line-color': ['match', ['get', 'ice'], 1, c.contourIce, c.contour],
      'line-width': ['interpolate', ['linear'], ['zoom'], 12, ['case', ['has', 'major'], 0.7, 0.35], 16, ['case', ['has', 'major'], 1.6, 0.7]],
      'line-opacity': c.contourOpacity,
    },
  })
  const poi = (id: string, kinds: string[], icon: string, minzoom: number, color: string, extra: object = {}): LayerSpecification => ({
    ...base(id, 'poi'), type: 'symbol', minzoom, filter: is('class', ...kinds),
    layout: {
      'icon-image': icon, 'icon-size': zoom(12, 0.75, 16, 1), 'icon-optional': false,
      'text-field': ['step', ['zoom'], ['get', 'name'], 13, ['concat', ['coalesce', ['get', 'name'], ''], ['case', ['has', 'ele'], ['concat', '\n', ['get', 'ele']], '']]],
      'text-font': MEDIUM, 'text-size': zoom(12, 10, 16, 13), 'text-anchor': 'top', 'text-offset': [0, 0.6], 'text-optional': true, 'text-max-width': 8,
      'symbol-sort-key': ['-', 0, ['to-number', ['get', 'ele'], 0]], ...extra,
    },
    paint: { 'text-color': color, 'text-halo-color': c.halo, 'text-halo-width': 1.4 },
  })
  const place = (id: string, kinds: string[], minzoom: number, size: ExpressionSpecification, font = MEDIUM): LayerSpecification => ({
    ...base(id, 'place'), type: 'symbol', minzoom, filter: is('class', ...kinds),
    layout: { 'text-field': ['get', 'name'], 'text-font': font, 'text-size': size, 'text-max-width': 8 },
    paint: { 'text-color': c.ink, 'text-halo-color': c.halo, 'text-halo-width': 1.5 },
  })

  return [
    { id: `${PREFIX}ground`, type: 'background', paint: { 'background-color': c.ground } },
    { ...base('landcover', 'landcover'), type: 'fill', paint: {
      'fill-color': ['match', ['get', 'class'], 'wood', c.wood, 'scrub', c.scrub, 'grass', c.grass, 'rock', c.rock, 'scree', c.scree, 'wetland', c.wetland, c.ground],
      'fill-antialias': false } },
    { ...base('residential', 'residential'), type: 'fill', paint: { 'fill-color': c.residential } },
    { ...base('glacier', 'glacier'), type: 'fill', paint: { 'fill-color': c.glacier } },
    ...(hasRelief ? [{
      id: `${PREFIX}shade`, type: 'hillshade', source: SHADE_SOURCE,
      paint: { 'hillshade-exaggeration': c.shade, 'hillshade-shadow-color': c.shadeColor, 'hillshade-highlight-color': '#ffffff', 'hillshade-accent-color': c.shadeColor },
    } as LayerSpecification] : []),
    { ...base('water', 'water'), type: 'fill', paint: { 'fill-color': c.water } },
    contour('contour', 12, ['==', ['%', ['get', 'ele'], 50], 0]),
    // tous les 10 m de pres seulement : en paroi, et en 3D surtout, elles se touchent
    contour('contour-fine', 14.6, ['!=', ['%', ['get', 'ele'], 50], 0]),
    { ...base('glacier-edge', 'glacier'), type: 'line', minzoom: 11, paint: { 'line-color': c.glacierEdge, 'line-width': zoom(11, 0.4, 16, 1.4) } },
    { ...base('waterway', 'waterway'), type: 'line', layout: line, paint: {
      'line-color': c.water, 'line-width': ['interpolate', ['linear'], ['zoom'], 9, 0.6, 14, ['match', ['get', 'class'], 'river', 2.6, 1.1], 17, ['match', ['get', 'class'], 'river', 7, 2.4]] } },
    { ...base('cliff', 'relief_line'), type: 'line', minzoom: 13, filter: is('class', 'cliff'), paint: { 'line-color': c.cliff, 'line-width': zoom(13, 0.8, 17, 2.2) } },
    { ...base('building', 'building'), type: 'fill', minzoom: 14, paint: { 'fill-color': c.building } },

    { ...base('road-edge', 'way'), type: 'line', layout: line, filter: is('class', 'motorway', 'main', 'minor'), paint: {
      'line-color': c.roadEdge, 'line-opacity': ['case', ['has', 'tunnel'], 0.3, 1],
      'line-width': ['interpolate', ['exponential', 1.5], ['zoom'], 7, 0.5, 12, ['match', ['get', 'class'], 'motorway', 4, 'main', 3, 1.2], 17, ['match', ['get', 'class'], 'motorway', 18, 'main', 15, 9]] } },
    { ...base('road', 'way'), type: 'line', minzoom: 9, layout: line, filter: all(is('class', 'motorway', 'main', 'minor'), ['!', ['has', 'tunnel']]), paint: {
      'line-color': ['match', ['get', 'class'], 'motorway', c.motorway, 'main', c.main, c.road],
      'line-width': ['interpolate', ['exponential', 1.5], ['zoom'], 9, 0.3, 12, ['match', ['get', 'class'], 'motorway', 2.6, 'main', 1.8, 0.5], 17, ['match', ['get', 'class'], 'motorway', 15, 'main', 12, 6.5]] } },
    { ...base('track', 'way'), type: 'line', minzoom: 12, filter: is('class', 'track'), paint: {
      'line-color': c.track, 'line-width': zoom(12, 0.7, 14, 1.4, 17, 3.2), 'line-dasharray': [6, 1.2], 'line-opacity': ['case', ['has', 'closed'], 0.4, 1] } },
    ...trails,
    { ...base('ferrata', 'way'), type: 'line', minzoom: 12, filter: is('class', 'ferrata'), paint: {
      'line-color': FERRATA.color, 'line-width': zoom(12, 0.7 * FERRATA.width, 17, 2 * FERRATA.width), 'line-dasharray': FERRATA.dash! } },
    { ...base('rail', 'transport'), type: 'line', filter: is('class', 'rail'), paint: { 'line-color': '#57534e', 'line-width': zoom(11, 0.8, 17, 2.4) } },
    { ...base('rail-ties', 'transport'), type: 'line', minzoom: 13, filter: is('class', 'rail'), paint: { 'line-color': '#57534e', 'line-width': zoom(13, 3, 17, 7), 'line-dasharray': [0.15, 2] } },
    { ...base('lift', 'transport'), type: 'line', filter: is('class', 'lift'), paint: { 'line-color': '#78716c', 'line-width': zoom(11, 0.5, 17, 1.4) } },

    { ...base('contour-text', 'contour'), type: 'symbol', minzoom: 13, filter: ['has', 'major'], layout: {
      'symbol-placement': 'line', 'text-field': ['to-string', ['get', 'ele']], 'text-font': REGULAR, 'text-size': 9.5, 'symbol-spacing': 380, 'text-max-angle': 25 },
      paint: { 'text-color': ['match', ['get', 'ice'], 1, c.waterText, c.contour], 'text-halo-color': c.halo, 'text-halo-width': 1.2 } },
    { ...base('waterway-text', 'waterway'), type: 'symbol', minzoom: 13, layout: {
      'symbol-placement': 'line', 'text-field': ['get', 'name'], 'text-font': ITALIC, 'text-size': 10.5, 'symbol-spacing': 400 },
      paint: { 'text-color': c.waterText, 'text-halo-color': c.halo, 'text-halo-width': 1.2 } },
    { ...base('way-text', 'way'), type: 'symbol', minzoom: 14, filter: ['has', 'name'], layout: {
      'symbol-placement': 'line', 'text-field': ['get', 'name'], 'text-font': REGULAR, 'text-size': 10, 'symbol-spacing': 450, 'text-offset': [0, -0.8] },
      paint: { 'text-color': c.ink, 'text-halo-color': c.halo, 'text-halo-width': 1.3 } },
    place('locality', ['locality', 'isolated_dwelling'], 14, zoom(14, 9.5, 17, 12), ITALIC),
    place('hamlet', ['hamlet'], 13, zoom(13, 10, 16, 13), REGULAR),
    { ...base('area-text', 'area_name'), type: 'symbol', minzoom: 11.5, layout: { 'text-field': ['get', 'name'], 'text-font': ITALIC, 'text-size': zoom(11, 10, 15, 14), 'text-max-width': 7, 'text-letter-spacing': 0.05 },
      paint: { 'text-color': c.waterText, 'text-halo-color': c.halo, 'text-halo-width': 1.2 } },
    poi('spring', ['spring'], 'map-spring', 15, c.waterText),
    poi('saddle', ['saddle'], 'map-saddle', 13, c.ink),
    poi('bivouac', ['bivouac'], 'map-bivouac', 14, c.hut),
    poi('peak', ['peak'], 'map-peak', 12, c.peak),
    poi('hut', ['hut'], 'map-hut', 12, c.hut, { 'text-font': MEDIUM }),
    place('village', ['village'], 11, zoom(11, 11, 15, 15)),
    place('town', ['town'], 8, zoom(8, 11, 14, 19)),
    place('city', ['city'], 6, zoom(6, 12, 13, 22)),
  ]
}
