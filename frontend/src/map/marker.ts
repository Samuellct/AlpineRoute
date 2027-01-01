// picto de bibliotheque en marqueur, avec un nom pour les lecteurs d'ecran
import { Marker, type MarkerOptions } from 'maplibre-gl'
import { marker as pin } from '../design/lines.gen.json'

function svgIcon({ box, paths }: { box: string; paths: string[] }, size: number, color: string): SVGSVGElement {
  const ns = 'http://www.w3.org/2000/svg'
  const svg = document.createElementNS(ns, 'svg')
  for (const [k, v] of Object.entries({ viewBox: box, width: size, height: size, 'aria-hidden': true })) svg.setAttribute(k, String(v))
  for (const d of paths) {
    const path = document.createElementNS(ns, 'path')
    for (const [k, v] of Object.entries({ d, fill: color, stroke: pin.fill, 'stroke-width': 22, 'paint-order': 'stroke' })) path.setAttribute(k, String(v))
    svg.append(path)
  }
  return svg
}

export function markerOf(icon: { box: string; paths: string[] }, size: number, color: string, label: string, options: MarkerOptions = {}) {
  const element = document.createElement('div')
  element.append(svgIcon(icon, size, color))
  const marker = new Marker({ element, ...options })
  // maplibre nomme tous les siens pareil
  element.setAttribute('role', 'img')
  element.setAttribute('aria-label', label)
  element.removeAttribute('tabindex')
  return marker
}
