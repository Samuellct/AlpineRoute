// les trois parts de l'etat : demande, calcul, affichage. Le survol et les suppressions sont a part (store.ts)
import { createContext, useContext, type Dispatch } from 'react'
import type { CalcAction, CalcState } from './calc'
import type { DisplayState } from './display'
import type { RouteRequest } from './request'

export const RequestContext = createContext<readonly [RouteRequest, Dispatch<Partial<RouteRequest>>] | null>(null)
export const CalcContext = createContext<readonly [CalcState, Dispatch<CalcAction>] | null>(null)
export const DisplayContext = createContext<readonly [DisplayState, Dispatch<Partial<DisplayState>>] | null>(null)

function found<T>(value: T | null): T {
  if (value === null) throw new Error('hors de AppProvider')
  return value
}

export const useRequest = () => found(useContext(RequestContext))
export const useCalc = () => found(useContext(CalcContext))
export const useDisplay = () => found(useContext(DisplayContext))
