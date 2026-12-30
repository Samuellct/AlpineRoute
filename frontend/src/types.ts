// types partages frontend

export type Coord3D = [number, number, number | null] // [lon, lat, ele], ele null si inconnue

export interface RouteProperties {
  route_index: number
  is_optimal: boolean
  distance_km: number
  dplus_m: number
  dminus_m: number
  time_tobler_h: number
  glacier_pct: number | null   // null : contours indisponibles
  ungraded_km?: number
  glacier_km?: number          // absent sous 20 m, la precision des contours
  cost_total: number
  n_points: number
  warnings?: RouteWarning[]    // propres a ce trace
  resolution_m?: number        // absente d'un itineraire tout en sentiers
  strategy?: string
  variant_name?: string        // course connue, proposee a cote du premier choix
  elevation_source?: string | null
  sac_scale_segments?: { from_km: number; to_km: number; sac_scale: number }[]
  out_of_profile?: { reason: 'grade' | 'via_ferrata' | 'glacier' | 'slope' | 'zone' | 'unverified_slope' | 'protected' | 'drawn'; km: number }[]
  steep_passages?: SteepPassage[]
  drawn_km?: number            // suit une trace dessinee, pas relevee au GPS
  drawn_spans?: [number, number][]
  duration?: DurationRange
  daylight?: { month: number; sunrise_h: number; sunset_h: number }   // heure locale, horizon degage
  sun?: SunTable | null      // null hors de l'edition de donnees
}

// duree ecoulee, pauses comprises ; moving_h = marche seule
export interface DurationRange {
  activity: Activity
  moving_h: number
  p25_h: number
  p50_h: number
  p75_h: number
  p90_h: number
}

// ensoleillement direct (0 a 1) par troncon, une valeur par demi-heure locale depuis minuit
export interface SunSegment {
  from_km: number
  to_km: number
  at: number                 // part de la duree ecoulee a mi-troncon
  sun: number[]
}

export interface SunTable {
  slot_h: number
  segments: SunSegment[]
}

// troncon a plus de 45 deg ; very_steep = parties a plus de 55 deg
export interface SteepPassage {
  from_km: number
  to_km: number
  length_m: number
  max_deg: number
  on_trail: boolean
  very_steep: [number, number][]
  heights_m?: (number | null)[]   // denivele de chaque partie de very_steep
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

export type Activity = 'hiking' | 'alpinism'

// profil du marcheur : activite, cotation max T1-T6, glacier, escalade (via ferrata)
export interface HikerProfile {
  activity: Activity
  max_grade: number
  glacier: boolean
  climbing: boolean
}

// prudent d'office ; rien pour l'alpinisme, le marcheur choisit
export const DEFAULT_HIKING: HikerProfile = { activity: 'hiking', max_grade: 2, glacier: false, climbing: false }

// profil en cours de saisie, null = pas encore choisi
export type ProfileDraft = Pick<HikerProfile, 'activity'> & {
  [K in 'max_grade' | 'glacier' | 'climbing']: HikerProfile[K] | null
}

export interface RouteParams {
  month: number
  acclimatized: boolean
  n_alternatives: number
}

export interface MarkerPoint {
  lng: number
  lat: number
}

// tout ce qui change le resultat d'un calcul
export interface CalcInput {
  start: MarkerPoint
  end: MarkerPoint
  params: RouteParams
  profile: HikerProfile
}

export type BasemapId = 'plan' | 'satellite' | 'topo-global' | 'satellite-global'

export type OverlayId = 'slopes' | 'cost' | 'glaciers' | 'alpine-routes' | 'segments' | 'altitude' | 'track-altitude'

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
  glacier_pct: number | null
  cost_total: number | null
  computation_time_s: number
}

export interface RouteDetail extends RouteSummary {
  geojson: RouteFeature
  warnings?: RouteWarning[]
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

// profil altimetrique a l'ecran ? (rien a tracer sans altitude)
export function profileShown(s: { routeResult: RouteResult | null; selectedRouteIndex: number; profileVisible: boolean }): boolean {
  const route = getSelectedRoute(s.routeResult, s.selectedRouteIndex)
  return s.profileVisible && !!route?.geometry.coordinates.some(c => c[2] != null)
}
