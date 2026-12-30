// motifs et avertissements d'un itineraire ; le fichier GPX, lui, vient du serveur
import type { RouteFeature, RouteProperties, RouteResult, RouteWarning } from './types'

type Reason = NonNullable<RouteProperties['out_of_profile']>[number]['reason']

export const EXPORT_TEXT = 'Tracé non vérifié sur le terrain, à relire avant de partir.'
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

// ceux du calcul entier, puis ceux de ce trace, jamais ceux d'un autre trace
export function warningsOf(result: RouteResult, route: RouteFeature): RouteWarning[] {
  const own = new Set((result.routes ?? [result.route]).flatMap(r => r?.properties.warnings ?? []).map(w => w.message))
  return [...(result.warnings ?? []).filter(w => !own.has(w.message)), ...(route.properties.warnings ?? [])]
}
