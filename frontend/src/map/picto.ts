// picto de bibliotheque -> image pour la carte, avec son lisere
import { route } from '../design/lines.gen.json'

export const RATIO = 2

interface Picto { box: string; paths: string[] }

export function draw({ box, paths }: Picto, size: number, color: string, halo: number, bold = 0): ImageData {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = size * RATIO
  const g = canvas.getContext('2d')!
  const [x, y, w] = box.split(' ').map(Number)
  // marge pour le lisere
  const scale = (size - halo * 2) / w
  g.setTransform(scale * RATIO, 0, 0, scale * RATIO, (halo - x * scale) * RATIO, (halo - y * scale) * RATIO)
  g.lineJoin = 'round'
  const shape = new Path2D(paths.join(' '))
  if (halo) {
    g.strokeStyle = route.halo
    g.lineWidth = halo * 2 / scale + bold
    g.stroke(shape)
  }
  g.fillStyle = g.strokeStyle = color
  if (bold) {
    g.lineWidth = bold
    g.stroke(shape)
  }
  g.fill(shape)
  return g.getImageData(0, 0, canvas.width, canvas.height)
}
