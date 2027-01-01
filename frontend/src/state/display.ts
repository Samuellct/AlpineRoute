// ce qui est a l'ecran : fond, calques, panneaux. Rien ici ne vient du serveur
import type { Activity, BasemapId, OverlayId, RouteFeature, ShownResult } from '../types'
import { coordsOf, getSelectedRoute } from '../types'

export type PanelId = 'settings' | 'layers'

export interface DisplayState {
  basemap: BasemapId
  overlays: OverlayId[]
  is3D: boolean
  panel: PanelId | null        // un seul volet a la fois
  sheet: 0 | 1 | 2             // feuille du telephone : basse, moitie, pleine
  // choix faits sur un resultat ou un trace precis : un autre repart de zero
  editing: ShownResult | null  // saisie rouverte par-dessus ce resultat
  selected: { of: ShownResult; index: number } | null
  profileHidden: boolean
  passage: { of: RouteFeature; index: number } | null
  avoided: { of: RouteFeature; list: number[] } | null
  dialog: { activity: Activity; thenCalc: boolean } | null   // niveau a choisir, accord a donner
  placing: 'start' | 'end' | null   // prochain clic sur la carte
  drawing: boolean
  drawnZone: object | null     // zone dessinee, a nommer
}

export const initialDisplay: DisplayState = {
  basemap: 'osm', overlays: ['trails'], is3D: false, panel: null, sheet: 1, editing: null,
  selected: null, profileHidden: false, passage: null, avoided: null, dialog: null, placing: null, drawing: false, drawnZone: null,
}

export const selectedIndex = (d: DisplayState, result: ShownResult | null): number =>
  d.selected && d.selected.of === result ? d.selected.index : 0

export const shownRoute = (d: DisplayState, result: ShownResult | null): RouteFeature | null =>
  getSelectedRoute(result, selectedIndex(d, result))

// la fiche est a l'ecran, pas la saisie ?
export const resultShown = (d: DisplayState, result: ShownResult | null): boolean =>
  !!shownRoute(d, result) && d.editing !== result

// rien a tracer sans altitude
export const hasProfile = (route: RouteFeature | null): boolean => !!route && coordsOf(route).some(c => c[2] != null)

export const profileShown = (d: DisplayState, result: ShownResult | null): boolean =>
  resultShown(d, result) && !d.profileHidden && hasProfile(shownRoute(d, result))

export const pickedPassage = (d: DisplayState, route: RouteFeature | null): number | null =>
  d.passage && d.passage.of === route ? d.passage.index : null

const NONE: number[] = []
export const avoidedOf = (d: DisplayState, route: RouteFeature | null): number[] =>
  d.avoided && d.avoided.of === route ? d.avoided.list : NONE

export const toggled = <T,>(list: T[], id: T): T[] =>
  list.includes(id) ? list.filter(o => o !== id) : [...list, id]
