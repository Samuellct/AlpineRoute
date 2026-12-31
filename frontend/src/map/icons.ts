// symboles de la carte : pictos de design/icons.json poses dans un canvas, aucun fichier a charger
import type { Map } from 'maplibre-gl'
import { bivouac, hut, peak, spring } from '../design/icons.json'
import c from '../design/basemap.gen.json'
import { RATIO, draw } from './picto'

// le col garde son trait : aucun picto de col dans les bibliotheques retenues
const SADDLE = 'M3 5c1.5 5 3.5 7.5 6 7.5S13.5 10 15 5'

function saddle(): ImageData {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 18 * RATIO
  const g = canvas.getContext('2d')!
  g.scale(RATIO, RATIO)
  g.lineCap = 'round'
  for (const [color, w] of [[c.halo, 4.5], [c.peakIcon, 2]] as const) {
    g.strokeStyle = color
    g.lineWidth = w
    g.stroke(new Path2D(SADDLE))
  }
  return g.getImageData(0, 0, canvas.width, canvas.height)
}

export function addMapIcons(map: Map) {
  const add = (id: string, image: () => ImageData) => {
    if (!map.hasImage(id)) map.addImage(id, image(), { pixelRatio: RATIO })
  }
  add('map-peak', () => draw(peak, 17, c.peakIcon, 1.2))
  add('map-saddle', saddle)
  add('map-hut', () => draw(hut, 19, c.hut, 1.2))
  add('map-bivouac', () => draw(bivouac, 19, c.hut, 1.2))
  add('map-spring', () => draw(spring, 18, c.spring, 1.2))
}
