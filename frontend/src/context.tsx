// state global - context + useReducer
import { createContext, useContext, useReducer, type ReactNode } from 'react'
import { DEFAULT_HIKING } from './types'
import { DEFAULT_DEPARTURE_H } from './sun'
import { MT_KEY } from './maptiler'
import type {
  Activity, CalcInput, MarkerPoint, RouteParams, RouteResult, HikerProfile,
  BasemapId, OverlayId, SidebarTab, RouteSummary, RouteDetail, UserZone,
} from './types'

const PROFILE_KEY = 'alpineroute.hikerProfile'

function parseProfile(p: Partial<HikerProfile> | null | undefined): HikerProfile | null {
  if (!p || typeof p.max_grade !== 'number' || p.max_grade < 1 || p.max_grade > 6) return null
  return {
    activity: p.activity === 'alpinism' ? 'alpinism' : 'hiking',
    max_grade: p.max_grade, glacier: !!p.glacier, climbing: !!p.climbing,
  }
}

function readStore() {
  try {
    return JSON.parse(localStorage.getItem(PROFILE_KEY) ?? 'null')
  } catch {
    return null
  }
}

// avant la version 2, un clic sur Alpinisme enregistrait T6, glacier et escalade sans rien demander
const STORE_VERSION = 2

function confirmedProfile(activity: Activity): HikerProfile | null {
  const store = readStore()
  if (!store || (activity === 'alpinism' && store.version !== STORE_VERSION)) return null
  return parseProfile(store.by_activity?.[activity])
    ?? ((store.activity ?? 'hiking') === activity ? parseProfile(store) : null)
}

// profil garde dans le navigateur ; null = jamais choisi -> demande avant le 1er calcul
function loadHikerProfile(): HikerProfile | null {
  const current = parseProfile(readStore())
  return current && (confirmedProfile(current.activity) ?? confirmedProfile('hiking'))
}

// dernier profil regle pour cette activite ; null = alpinisme jamais regle, a demander
// eslint-disable-next-line react-refresh/only-export-components
export function profileFor(activity: Activity): HikerProfile | null {
  return confirmedProfile(activity) ?? (activity === 'hiking' ? DEFAULT_HIKING : null)
}

// le profil courant a la racine, et un par activite a cote
// eslint-disable-next-line react-refresh/only-export-components
export function saveHikerProfile(p: HikerProfile) {
  const kept = Object.fromEntries((['hiking', 'alpinism'] as const)
    .map(a => [a, confirmedProfile(a)]).filter(([, v]) => v))
  localStorage.setItem(PROFILE_KEY, JSON.stringify({
    ...p, version: STORE_VERSION, by_activity: { ...kept, [p.activity]: p },
  }))
}

// -- state --
export interface AppState {
  startPoint: MarkerPoint | null
  endPoint: MarkerPoint | null
  params: RouteParams
  departureHour: number | null // null = heure par defaut de l'activite
  calcStatus: 'idle' | 'running' | 'done' | 'error'
  progress: number
  progressStep: string
  errorMessage: string | null
  routeResult: RouteResult | null
  hoveredIndex: number | null
  basemap: BasemapId
  sidebarOpen: boolean
  is3D: boolean
  selectedRouteIndex: number // routes alternatives
  activeTab: SidebarTab
  historyRoutes: RouteSummary[]
  historyLoading: boolean
  loadedHistoryRoute: RouteDetail | null
  zones: UserZone[] //fonctionnemnt bof bof a delete pour la v2
  drawingMode: boolean
  pendingZoneGeojson: object | null
  zoneFormOpen: boolean
  activeOverlays: OverlayId[]
  profileVisible: boolean
  hikerProfile: HikerProfile | null
  hikerDialog: Activity | null // activite dont on regle le profil, null = ferme
  calcAfterProfile: boolean // le dialogue a ete ouvert par le bouton Calculer
  calcId: number            // calcul suivi ; les messages d'un autre sont ignores
  calcInput: CalcInput | null // ce qui a ete envoye
  resultKey: string | null  // reglages du resultat affiche, cf settingsKey
}

const defaultParams: RouteParams = {
  month: 7,
  acclimatized: true,
  n_alternatives: 2,
}

const initialState: AppState = {
  startPoint: null,
  endPoint: null,
  params: defaultParams,
  departureHour: null,
  calcStatus: 'idle',
  progress: 0,
  progressStep: '',
  errorMessage: null,
  routeResult: null,
  hoveredIndex: null,
  basemap: 'plan',
  sidebarOpen: true,
  is3D: !!MT_KEY,
  selectedRouteIndex: 0,
  activeTab: 'calcul',
  historyRoutes: [],
  historyLoading: false,
  loadedHistoryRoute: null,
  zones: [],
  drawingMode: false,
  pendingZoneGeojson: null,
  zoneFormOpen: false,
  activeOverlays: [],
  profileVisible: true,
  hikerProfile: loadHikerProfile(),
  hikerDialog: null,
  calcAfterProfile: false,
  calcId: 0,
  calcInput: null,
  resultKey: null,
}

// eslint-disable-next-line react-refresh/only-export-components
export function departureOf(state: AppState): number {
  return state.departureHour ?? DEFAULT_DEPARTURE_H[state.hikerProfile?.activity ?? 'hiking']
}

// reglages dont depend le calcul ; l'heure de depart n'en est pas
function settingsKey(s: AppState): string {
  return JSON.stringify([s.startPoint, s.endPoint, s.params, s.hikerProfile, s.zones.filter(z => z.active).map(z => z.id).sort()])
}

// un reglage a bouge depuis le calcul affiche
// eslint-disable-next-line react-refresh/only-export-components
export function isStale(s: AppState): boolean {
  return s.routeResult !== null && s.resultKey !== null && s.resultKey !== settingsKey(s)
}

// -- actions --
type Action =
  | { type: 'SET_START_POINT'; point: MarkerPoint | null }
  | { type: 'SET_END_POINT'; point: MarkerPoint | null }
  | { type: 'SET_PARAMS'; params: Partial<RouteParams> }
  | { type: 'SET_DEPARTURE'; hour: number }
  | { type: 'CALC_START' }
  | { type: 'CALC_CANCEL' }
  | { type: 'CALC_PROGRESS'; calcId: number; progress: number; step: string }
  | { type: 'CALC_DONE'; calcId: number; result: RouteResult }
  | { type: 'CALC_ERROR'; calcId: number; message: string }
  | { type: 'SET_HOVERED_INDEX'; index: number | null }
  | { type: 'SET_BASEMAP'; basemap: BasemapId }
  | { type: 'TOGGLE_SIDEBAR' }
  | { type: 'TOGGLE_3D' }
  | { type: 'SELECT_ROUTE'; index: number }
  | { type: 'SET_TAB'; tab: SidebarTab }
  | { type: 'HISTORY_LOADING' }
  | { type: 'HISTORY_LOADED'; routes: RouteSummary[] }
  | { type: 'LOAD_HISTORY_ROUTE'; detail: RouteDetail }
  | { type: 'CLEAR_HISTORY_ROUTE' }
  | { type: 'SET_ZONES'; zones: UserZone[] }
  | { type: 'ADD_ZONE'; zone: UserZone }
  | { type: 'REMOVE_ZONE'; id: number }
  | { type: 'SET_DRAWING_MODE'; active: boolean }
  | { type: 'SET_PENDING_ZONE'; geojson: object | null }
  | { type: 'SET_ZONE_FORM_OPEN'; open: boolean }
  | { type: 'TOGGLE_OVERLAY'; overlay: OverlayId }
  | { type: 'TOGGLE_PROFILE' }
  | { type: 'OPEN_HIKER_DIALOG'; activity: Activity; thenCalc: boolean }
  | { type: 'CLOSE_HIKER_DIALOG' }
  | { type: 'SET_HIKER_PROFILE'; profile: HikerProfile }
  | { type: 'RESET' }

function startCalc(state: AppState): AppState {
  const { startPoint: start, endPoint: end, params, hikerProfile: profile } = state
  if (!start || !end || !profile) return state
  return {
    ...state, calcStatus: 'running', progress: 0, progressStep: 'init', errorMessage: null,
    routeResult: null, selectedRouteIndex: 0, loadedHistoryRoute: null,
    calcId: state.calcId + 1, calcInput: { start, end, params, profile }, resultKey: settingsKey(state),
  }
}

function reducer(state: AppState, action: Action): AppState {
  // message d'un calcul abandonne
  if ('calcId' in action && (action.calcId !== state.calcId || state.calcStatus !== 'running')) return state
  switch (action.type) {
    case 'SET_START_POINT':
      return { ...state, startPoint: action.point }
    case 'SET_END_POINT':
      return { ...state, endPoint: action.point }
    case 'SET_PARAMS':
      return { ...state, params: { ...state.params, ...action.params } }
    case 'SET_DEPARTURE':
      return { ...state, departureHour: action.hour }
    case 'CALC_START':
      return startCalc(state)
    case 'CALC_CANCEL':
      return state.calcStatus === 'running' ? { ...state, calcStatus: 'idle', resultKey: null } : state
    case 'CALC_PROGRESS':
      return { ...state, progress: action.progress, progressStep: action.step }
    case 'CALC_DONE':
      return {
        ...state, calcStatus: 'done', progress: 100,
        progressStep: 'done', routeResult: action.result,
        selectedRouteIndex: 0, profileVisible: true,
      }
    case 'CALC_ERROR':
      return { ...state, calcStatus: 'error', errorMessage: action.message }
    case 'SET_HOVERED_INDEX':
      return { ...state, hoveredIndex: action.index }
    case 'SET_BASEMAP':
      return { ...state, basemap: action.basemap }
    case 'TOGGLE_SIDEBAR':
      return { ...state, sidebarOpen: !state.sidebarOpen }
    case 'TOGGLE_3D':
      return { ...state, is3D: !state.is3D }
    case 'SELECT_ROUTE':
      return { ...state, selectedRouteIndex: action.index, hoveredIndex: null }
    case 'SET_TAB':
      return { ...state, activeTab: action.tab }
    case 'HISTORY_LOADING':
      return { ...state, historyLoading: true }
    case 'HISTORY_LOADED':
      return { ...state, historyLoading: false, historyRoutes: action.routes }
    case 'LOAD_HISTORY_ROUTE': {
      // on peuple routeResult avec le geojson de la route historique
      const feat = action.detail.geojson
      const fakeResult: RouteResult = {
        status: 'ok',
        route: feat,
        computation_time_s: action.detail.computation_time_s,
        warnings: action.detail.warnings,
      }
      return {
        ...state, loadedHistoryRoute: action.detail,
        routeResult: fakeResult, calcStatus: 'done', errorMessage: null,
        selectedRouteIndex: 0, activeTab: 'calcul',
        calcId: state.calcId + 1, resultKey: settingsKey(state),
      }
    }
    case 'CLEAR_HISTORY_ROUTE':
      return { ...state, loadedHistoryRoute: null }
    case 'SET_ZONES':
      return { ...state, zones: action.zones }
    case 'ADD_ZONE':
      return { ...state, zones: [...state.zones, action.zone] }
    case 'REMOVE_ZONE':
      return { ...state, zones: state.zones.filter(z => z.id !== action.id) }
    case 'SET_DRAWING_MODE':
      return { ...state, drawingMode: action.active }
    case 'SET_PENDING_ZONE':
      return { ...state, pendingZoneGeojson: action.geojson }
    case 'SET_ZONE_FORM_OPEN':
      return { ...state, zoneFormOpen: action.open }
    case 'TOGGLE_PROFILE':
      return { ...state, profileVisible: !state.profileVisible }
    case 'OPEN_HIKER_DIALOG':
      return { ...state, hikerDialog: action.activity, calcAfterProfile: action.thenCalc }
    case 'CLOSE_HIKER_DIALOG':
      return { ...state, hikerDialog: null, calcAfterProfile: false }
    case 'SET_HIKER_PROFILE': {
      const next = { ...state, hikerProfile: action.profile, hikerDialog: null, calcAfterProfile: false }
      return state.calcAfterProfile ? startCalc(next) : next
    }
    case 'TOGGLE_OVERLAY': {
      const has = state.activeOverlays.includes(action.overlay)
      return {
        ...state,
        activeOverlays: has
          ? state.activeOverlays.filter(o => o !== action.overlay)
          : [...state.activeOverlays, action.overlay],
      }
    }
    case 'RESET':
      return {
        ...initialState, basemap: state.basemap,
        is3D: state.is3D, sidebarOpen: state.sidebarOpen,
        zones: state.zones, activeOverlays: state.activeOverlays,
        hikerProfile: state.hikerProfile, calcId: state.calcId + 1,
      }
    default:
      return state
  }
}

// -- context --
interface AppContextType {
  state: AppState
  dispatch: React.Dispatch<Action>
}

const AppContext = createContext<AppContextType | null>(null)

export function AppProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(reducer, initialState)
  return (
    <AppContext.Provider value={{ state, dispatch }}>
      {children}
    </AppContext.Provider>
  )
}

// eslint-disable-next-line react-refresh/only-export-components
export function useApp() {
  const ctx = useContext(AppContext)
  if (!ctx) throw new Error('useApp must be inside AppProvider')
  return ctx
}
