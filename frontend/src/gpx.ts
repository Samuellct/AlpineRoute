// fichier GPX d'un itineraire : trace, motif hors profil et avertissements
import type { RouteFeature, RouteProperties, RouteResult } from './types'

type Reason = NonNullable<RouteProperties['out_of_profile']>[number]['reason']

const REASON_LABELS: Record<Reason, string> = {
  grade: 'cotation au-dessus du profil',
  via_ferrata: 'via ferrata',
  glacier: 'glacier',
  slope: 'pente trop raide',
  zone: 'zone interdite',
}

function escapeXml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}

// ceux du calcul entier, puis ceux de ce trace ; ceux des autres traces n'ont rien a faire dans le fichier
function warningsOf(result: RouteResult, route: RouteFeature): string[] {
  const own = new Set((result.routes ?? [result.route]).flatMap(r => r?.properties.warnings ?? []).map(w => w.message))
  const shared = (result.warnings ?? [])
    .filter(w => !own.has(w.message) && !['out_of_profile_alternative', 'no_route_in_profile'].includes(w.code))
  return [...shared, ...(route.properties.warnings ?? [])].map(w => w.message)
}

export function toGPX(result: RouteResult, route: RouteFeature, name: string): string {
  const reasons = (route.properties.out_of_profile ?? []).map(r => REASON_LABELS[r.reason])
  const title = reasons.length ? `HORS PROFIL - ${name}` : name
  const desc = [...(reasons.length ? [`HORS PROFIL : ${reasons.join(', ')}.`] : []), ...warningsOf(result, route)].join('\n')
  const head = `<name>${escapeXml(title)}</name>${desc && `\n    <desc>${escapeXml(desc)}</desc>`}`
  // pas de <ele> qd l'altitude est inconnue (mieux que 0)
  const trkpts = route.geometry.coordinates.map(([lon, lat, ele]) =>
    typeof ele === 'number'
      ? `      <trkpt lat="${lat}" lon="${lon}"><ele>${ele}</ele></trkpt>`
      : `      <trkpt lat="${lat}" lon="${lon}"></trkpt>`
  ).join('\n')

  return `<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="AlpineRoute" xmlns="http://www.topografix.com/GPX/1/1">
  <metadata>
    ${head}
  </metadata>
  <trk>
    ${head}
    <trkseg>
${trkpts}
    </trkseg>
  </trk>
</gpx>`
}
