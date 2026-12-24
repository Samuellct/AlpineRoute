// types partages frontend

export type Coord3D = [number, number, number | null] // [lon, lat, ele], ele null si inconnue

export interface RouteProperties {
  route_index: number
  is_optimal: boolean
  distance_km: number
  dplus_m: number
  dminus_m: number
  time_tobler_h: number
  glacier_pct: number
  cost_total: number
  n_points: number
  resolution_m: number
  strategy?: string
  elevation_source?: string | null
  sac_scale_segments?: { from_km: number; to_km: number; sac_scale: number }[]
  out_of_profile?: { reason: 'grade' | 'via_ferrata' | 'glacier'; km: number }[]
}

export interface RouteFeature {
  type: 'Feature'
  geometry: {
    type: 'LineString'
    coordinates: Coord3D[]
  }
  properties: RouteProperties
}

export interface RouteWarning {
  code: string
  message: string
  layers?: string[]
}

export interface RouteResult {
  status: string
  route: RouteFeature | null
  computation_time_s: number
  routes?: RouteFeature[]
  n_routes?: number
  saved_route_id?: number
  warnings?: RouteWarning[]
  strategy?: string
  valhalla_available?: boolean
  layers_used?: string[]
  degraded_layers?: string[]
  dem_source?: string
  dem_resolution_m?: number
  coverage?: string
  snap_start_m?: number
  snap_end_m?: number
  job_id?: string
  dev_layers?: DevLayer[]
}

// calques dev d'un calcul (ALPINEROUTE_DEV_LAYERS cote serveur)
export type DevLayer = 'cost' | 'altitude'

export interface SSEMessage {
  progress: number
  step: string
  message: string
  status: string
  code?: string
  result?: RouteResult
}

// profil du marcheur : cotation max T1-T6, glacier, escalade (via ferrata)
export interface HikerProfile {
  max_grade: number
  glacier: boolean
  climbing: boolean
}

export const DEFAULT_HIKER_PROFILE: HikerProfile = { max_grade: 4, glacier: false, climbing: false }

export interface RouteParams {
  resolution: number
  month: number
  acclimatized: boolean
  n_alternatives: number
  anisotropic: boolean
}

export interface MarkerPoint {
  lng: number
  lat: number
}

export type BasemapId = 'plan' | 'satellite' | 'topo-global' | 'satellite-global'

export type OverlayId = 'slopes' | 'cost' | 'glaciers' | 'alpine-routes' | 'segments' | 'altitude'

// -- historique --

export interface RouteSummary {
  id: number
  created_at: string
  name: string | null
  start_lat: number
  start_lon: number
  end_lat: number
  end_lon: number
  distance_m: number
  dplus_m: number
  dminus_m: number
  time_tobler_h: number
  glacier_pct: number
  cost_total: number | null
  computation_time_s: number
}

export interface RouteDetail extends RouteSummary {
  geojson: RouteFeature
}

// -- zones --

export type ZoneType = 'crevasse' | 'serac' | 'cornice' | 'rockfall' | 'forbidden' | 'custom'

export interface UserZone {
  id: number
  name: string
  zone_type: ZoneType
  cost_multiplier: number
  geojson: object
  active: boolean
}

export interface ZoneCreatePayload {
  name: string
  zone_type: ZoneType
  cost_multiplier: number
  geojson: object
  active: boolean
}

export type SidebarTab = 'calcul' | 'historique'

// -- nominatim --

export interface PlaceResult {
  display_name: string
  lat: string
  lon: string
}

// helper route affichée
export function getSelectedRoute(
  routeResult: RouteResult | null,
  idx: number,
): RouteFeature | null {
  if (!routeResult) return null
  if (routeResult.routes && routeResult.routes[idx]) return routeResult.routes[idx]
  return routeResult.route
}
