// avertissements a montrer avec un itineraire
import type { RouteFeature, ShownResult, RouteWarning } from './types'

// ceux du calcul entier, puis ceux de ce trace, jamais ceux d'un autre trace
export function warningsOf(result: ShownResult, route: RouteFeature): RouteWarning[] {
  const own = new Set((result.routes ?? [result.route]).flatMap(r => r?.properties.warnings ?? []).map(w => w.message))
  return [...(result.warnings ?? []).filter(w => !own.has(w.message)), ...(route.properties.warnings ?? [])]
}
