// types de l'app. Ce qui vient du serveur est tire du contrat, jamais recopie
import type * as GeoJSON from 'geojson'
import type { components } from './api/schema'

type Schemas = components['schemas']

export type RouteFeature = Schemas['RouteFeature']
export type RouteProperties = Schemas['RouteProperties']
export type RouteWarning = Schemas['Warning']
export type RouteResult = Schemas['RouteResult']
// resultat a l'ecran : un itineraire enregistre n'a pas tout ce que donne un calcul
export type ShownResult = Pick<RouteResult, 'route' | 'computation_time_s'> & Partial<RouteResult>
export type RouteSummary = Schemas['RouteSummary']
export type RouteDetail = Schemas['RouteDetail']
export type SteepPassage = Schemas['SteepPassage']
export type TrackSegment = Schemas['Segment']
export type SunSegment = Schemas['SunPart']
export type JobState = Schemas['JobState']
export type PlaceResult = Schemas['Place']
export type UserZone = Schemas['Zone']
export type MapFile = Schemas['MapFile']
export type ZoneCreate = Schemas['ZoneCreate']
export type FeatureCollection = GeoJSON.FeatureCollection

export type Coord3D = [number, number, number | null] // [lon, lat, ele], ele null si inconnue
// le contrat ne sait dire que "liste de 2 ou 3 nombres"
export const coordsOf = (route: RouteFeature) => route.geometry.coordinates as Coord3D[]

// calques dev d'un calcul (ALPINEROUTE_DEV_LAYERS cote serveur)
export type DevLayer = 'cost' | 'altitude'

// les reglages fins sont absents tant que le marcheur n'y touche pas
type FineKey = 'max_slope_deg' | 'max_step_m' | 'stay_on_trails' | 'avoid_glacier' | 'pace'
export type LooseProfile = Schemas['HikerProfile']
export type HikerProfile = Required<Omit<Schemas['HikerProfile'], FineKey>> & { [K in FineKey]?: NonNullable<Schemas['HikerProfile'][K]> }
export type Activity = HikerProfile['activity']

// prudent d'office ; rien pour l'alpinisme, le marcheur choisit
export const DEFAULT_HIKING: HikerProfile = { activity: 'hiking', max_grade: 2, glacier: false, climbing: false }

// profil en cours de saisie, null = pas encore choisi
export type ProfileDraft = Pick<HikerProfile, 'activity' | FineKey> & {
  [K in 'max_grade' | 'glacier' | 'climbing']: HikerProfile[K] | null
}

export type RouteParams = Required<Pick<Schemas['RouteRequest'], 'month' | 'acclimatized' | 'n_alternatives'>> & {
  date?: string          // jour de la sortie, dans les 15 jours seulement
  conditions?: 'dry' | 'snowy'   // absent : le marcheur ne sait pas
}

export interface MarkerPoint {
  lng: number
  lat: number
  name?: string   // lieu choisi dans la recherche, pour l'ecran et l'historique seulement
}

// tout ce qui change le resultat d'un calcul
export interface CalcInput {
  start: MarkerPoint
  end: MarkerPoint
  params: RouteParams
  profile: HikerProfile
}

export type BasemapId = 'osm' | 'plan' | 'satellite'

export type OverlayId = 'trails' | 'slopes' | 'cost' | 'glaciers' | 'alpine-routes' | 'altitude'

export type ZoneType = 'crevasse' | 'serac' | 'cornice' | 'rockfall' | 'forbidden' | 'custom'

// helper route affichée
export function getSelectedRoute(
  routeResult: ShownResult | null,
  idx: number,
): RouteFeature | null {
  if (!routeResult) return null
  if (routeResult.routes && routeResult.routes[idx]) return routeResult.routes[idx]
  return routeResult.route
}
