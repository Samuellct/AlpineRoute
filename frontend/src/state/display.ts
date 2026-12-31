// ce qui est a l'ecran : fond, calques, panneaux. Rien ici ne vient du serveur
import type { Activity, BasemapId, OverlayId, ShownResult, SidebarTab } from '../types'
import { coordsOf, getSelectedRoute } from '../types'

export interface DisplayState {
  basemap: BasemapId
  overlays: OverlayId[]
  is3D: boolean
  sidebarOpen: boolean
  tab: SidebarTab
  // choix faits sur un resultat precis : un autre resultat repart du premier itineraire, profil ouvert
  selected: { of: ShownResult; index: number } | null
  profileHidden: ShownResult | null
  dialog: { activity: Activity; thenCalc: boolean } | null   // profil du marcheur a regler
  drawing: boolean
  drawnZone: object | null     // zone dessinee, a nommer
}

export const selectedIndex = (d: DisplayState, result: ShownResult | null): number =>
  d.selected && d.selected.of === result ? d.selected.index : 0

// profil altimetrique a l'ecran ? (rien a tracer sans altitude)
export function profileShown(d: DisplayState, result: ShownResult | null): boolean {
  const route = getSelectedRoute(result, selectedIndex(d, result))
  return !!route && d.profileHidden !== result && coordsOf(route).some(c => c[2] != null)
}

export const toggled = (list: OverlayId[], id: OverlayId): OverlayId[] =>
  list.includes(id) ? list.filter(o => o !== id) : [...list, id]
