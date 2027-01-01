// rouvrir un itineraire de l'historique
import { fetchRoute } from '../api'
import { placesOf } from '../place'
import type { RouteDetail } from '../types'
import { useCalc, useRequest } from './context'
import { parseProfile } from './profile'
import { useZones } from './queries'
import { settingsOf, type RouteRequest } from './request'

// itineraire enregistre -> la demande qui l'a produit. Ce qu'il ne porte pas reste tel quel
export function requestOf(d: RouteDetail, now: RouteRequest): RouteRequest {
  const profile = parseProfile(d.geojson?.properties.validity?.profile) ?? now.profile
  const said = d.geojson?.properties.validity?.conditions
  const [from, to] = placesOf(d.name)
  return {
    ...now,
    start: { lat: d.start_lat, lng: d.start_lon, name: from }, end: { lat: d.end_lat, lng: d.end_lon, name: to },
    params: { n_alternatives: now.params.n_alternatives, month: d.season_month, acclimatized: !!d.acclimatized, ...said && said !== 'unknown' && { conditions: said } },
    profile, activity: profile?.activity ?? now.activity,
  }
}

export function useOpenRoute() {
  const [request, setRequest] = useRequest()
  const [, dispatchCalc] = useCalc()
  const { data: zones } = useZones()
  // le profil du navigateur n'est pas remplace : seule la demande en cours prend celui de l'itineraire
  return async (id: number) => {
    const detail = await fetchRoute(id)
    const next = requestOf(detail, request)
    setRequest(next)
    dispatchCalc({
      type: 'show', settings: settingsOf(next, zones),
      result: {
        status: 'ok', route: detail.geojson, computation_time_s: detail.computation_time_s ?? 0,
        strategy: detail.geojson?.properties.strategy ?? undefined, warnings: detail.warnings,
      },
    })
  }
}
