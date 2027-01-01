// fond de carte : le fond OSM prepare par le projet, ou une image de l'IGN en ligne
import { useEffect, useState } from 'react'
import type * as maplibregl from 'maplibre-gl'
import type { BasemapId, MapFile } from '../types'
import { pmtilesUrl } from './pmtiles'
import { useCovered } from './useCoverage'

const ign = (layer: string, format: string) =>
  `https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=${layer}&STYLE=normal&FORMAT=image/${format}&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}`
const IGN = {
  plan: ign('GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2', 'png'),
  satellite: ign('ORTHOIMAGERY.ORTHOPHOTOS', 'jpeg'),
}

// tout ce qui est fond passe sous cette couche vide, les calques au-dessus
export const TOP = 'basemap-top'
const RASTER = 'basemap-ign'

export const emptyStyle: maplibregl.StyleSpecification = {
  version: 8,
  name: 'Izardo',
  glyphs: `${location.origin}/fonts/{fontstack}/{range}.pbf`,
  sources: {},
  layers: [{ id: TOP, type: 'background', layout: { visibility: 'none' } }],
}

export interface MapFiles { basemap?: MapFile | null; relief?: MapFile | null }

// hors du fichier OSM, ou s'il manque, Plan IGN prend le relais
export function useShownBasemap(map: maplibregl.Map | null, wanted: BasemapId, files: MapFiles | undefined): BasemapId | null {
  const covered = useCovered(map, files?.basemap?.bounds)
  if (wanted !== 'osm') return wanted
  if (!files) return null
  return files.basemap && covered ? 'osm' : 'plan'
}

export function useBasemap(map: maplibregl.Map | null, shown: BasemapId | null, files: MapFiles | undefined, graded: boolean) {
  const { basemap, relief } = files ?? {}
  const [colors, setColors] = useState<string[] | null>(null)   // celles des sentiers, une fois les couches OSM posees

  useEffect(() => {
    if (!map || !shown || shown === 'osm') return
    map.addSource(RASTER, { type: 'raster', tiles: [IGN[shown]], tileSize: 256, maxzoom: 18 })
    map.addLayer({ id: RASTER, type: 'raster', source: RASTER }, TOP)
    return () => {
      map.removeLayer(RASTER)
      map.removeSource(RASTER)
    }
  }, [map, shown])

  useEffect(() => {
    if (!map || shown !== 'osm' || !basemap) return
    let left = false
    let added: string[] = []
    const sources: Record<string, maplibregl.SourceSpecification> = {}
    Promise.all([import('./basemapStyle'), import('./icons')]).then(([style, icons]) => {
      if (left) return
      icons.addMapIcons(map)
      sources[style.BASEMAP_SOURCE] = { type: 'vector', url: pmtilesUrl(basemap.url) }
      if (relief) sources[style.SHADE_SOURCE] = { type: 'raster-dem', url: pmtilesUrl(relief.url), tileSize: 512, encoding: 'mapbox' }
      for (const [id, s] of Object.entries(sources)) map.addSource(id, s)
      const layers = style.basemapLayers(!!relief)
      added = layers.map(l => l.id)
      for (const l of layers) map.addLayer(l, TOP)
      setColors(style.TRAIL_COLORS)
    })
    return () => {
      left = true
      setColors(null)
      for (const id of added) map.removeLayer(id)
      for (const id of Object.keys(sources)) map.removeSource(id)
    }
  }, [map, shown, basemap, relief])

  // sans la difficulte, tous les sentiers prennent la couleur des sans cotation
  useEffect(() => {
    if (!map || !colors) return
    colors.forEach((color, n) => map.setPaintProperty(`osm-trail-${n}`, 'line-color', graded ? color : colors[0]))
  }, [map, colors, graded])
}
