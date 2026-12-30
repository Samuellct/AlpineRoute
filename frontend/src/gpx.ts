// fichier GPX d'un itineraire : trace, motif hors profil et avertissements
import type { RouteFeature, RouteProperties, RouteResult, RouteWarning } from './types'

type Reason = NonNullable<RouteProperties['out_of_profile']>[number]['reason']

export const STALE_TEXT = 'Réglages modifiés depuis ce calcul.'

export const REASON_LABELS: Record<Reason, string> = {
  grade: 'cotation au-dessus du profil',
  via_ferrata: 'via ferrata',
  glacier: 'glacier',
  slope: 'pente trop raide',
  zone: 'zone interdite',
  unverified_slope: 'pente non vérifiée',
  protected: 'hors sentier interdit',
  drawn: 'trace dessinée sur glacier',
}

function escapeXml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}

// ceux du calcul entier, puis ceux de ce trace, jamais ceux d'un autre trace
export function warningsOf(result: RouteResult, route: RouteFeature): RouteWarning[] {
  const own = new Set((result.routes ?? [result.route]).flatMap(r => r?.properties.warnings ?? []).map(w => w.message))
  return [...(result.warnings ?? []).filter(w => !own.has(w.message)), ...(route.properties.warnings ?? [])]
}

// meme ligne que l'export du serveur (api/main.py)
const DATA_CREDIT = "Données : contributeurs d'OpenStreetMap (ODbL), IGN, ESA WorldCover, Copernicus GLO-30, RGI 7.0."

export function toGPX(result: RouteResult, route: RouteFeature, name: string, stale = false): string {
  const reasons = (route.properties.out_of_profile ?? []).map(r => REASON_LABELS[r.reason])
  const title = reasons.length ? `HORS PROFIL - ${name}` : name
  const warnings = warningsOf(result, route)
    // ils parlent d'un autre trace que celui du fichier
    .filter(w => !['out_of_profile_alternative', 'no_route_in_profile'].includes(w.code))
    .map(w => w.message)
  const desc = [
    ...(reasons.length ? [`HORS PROFIL : ${reasons.join(', ')}.`] : []),
    ...(stale ? [STALE_TEXT] : []),
    ...warnings, DATA_CREDIT,
  ].join('\n')
  const head = `<name>${escapeXml(title)}</name>\n    <desc>${escapeXml(desc)}</desc>`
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
    <copyright author="${escapeXml(DATA_CREDIT)}"><license>https://opendatacommons.org/licenses/odbl/1-0/</license></copyright>
  </metadata>
  <trk>
    ${head}
    <trkseg>
${trkpts}
    </trkseg>
  </trk>
</gpx>`
}
