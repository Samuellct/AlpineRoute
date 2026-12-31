// symboles du fond, dessines ici : aucun fichier a charger
import type { Map } from 'maplibre-gl'
import { basemap as c, route } from '../design/tokens.json'

const SIZE = 18
const RATIO = 2

const ICONS: Record<string, { path: string; fill: string; stroke?: string }> = {
  'map-peak': { path: 'M9 4l5.5 9.5h-11z', fill: c.peakIcon },
  'map-saddle': { path: 'M3 5c1.5 5 3.5 7.500 6 7.500S13.500 10 15 5', fill: 'none', stroke: c.peakIcon },
  'map-hut': { path: 'M9 2.500L2 8.500h1.800V15h10.400V8.500H16zM7.500 15v-4h3v4', fill: c.hut },
  'map-bivouac': { path: 'M9 4L2.500 14.500h13zM9 9l2.500 5.500h-5z', fill: c.hut },
  'map-spring': { path: 'M9 3c2.500 3.500 4 5.500 4 7.500a4 4 0 0 1-8 0C5 8.500 6.500 6.500 9 3z', fill: c.spring },
}

export function addMapIcons(map: Map) {
  for (const [id, { path, fill, stroke }] of Object.entries(ICONS)) {
    if (map.hasImage(id)) continue
    const canvas = document.createElement('canvas')
    canvas.width = canvas.height = SIZE * RATIO
    const g = canvas.getContext('2d')!
    g.scale(RATIO, RATIO)
    const shape = new Path2D(path)
    g.lineJoin = g.lineCap = 'round'
    // lisere clair, lisible sur foret comme sur rocher
    g.strokeStyle = c.halo
    g.lineWidth = stroke ? 4.5 : 2.5
    g.stroke(shape)
    if (stroke) {
      g.strokeStyle = stroke
      g.lineWidth = 2
      g.stroke(shape)
    } else {
      g.fillStyle = fill
      g.fill(shape, 'evenodd')
    }
    map.addImage(id, g.getImageData(0, 0, canvas.width, canvas.height), { pixelRatio: RATIO })
  }
}

// motif du hors sentier : pointe dans le sens de la marche, sur fond clair
export const CHEVRON = { width: 11, height: 9, path: 'M3 1.200L7.200 4.500L3 7.800' }

export function addChevrons(map: Map) {
  for (const [id, color] of [['chevron', route.line], ['chevron-beyond', route.beyond]]) {
    const canvas = document.createElement('canvas')
    canvas.width = CHEVRON.width * RATIO
    canvas.height = CHEVRON.height * RATIO
    const g = canvas.getContext('2d')!
    g.scale(RATIO, RATIO)
    g.fillStyle = route.halo
    g.fillRect(0, 0, CHEVRON.width, CHEVRON.height)
    g.strokeStyle = color
    g.lineWidth = 2.6
    g.lineJoin = 'round'
    g.stroke(new Path2D(CHEVRON.path))
    map.addImage(id, g.getImageData(0, 0, canvas.width, canvas.height), { pixelRatio: RATIO })
  }
}
