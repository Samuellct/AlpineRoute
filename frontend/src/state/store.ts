// petite valeur partagee hors de react : seuls ceux qui s'abonnent sont prevenus
import { useSyncExternalStore } from 'react'
import type { RouteFeature } from '../types'

export interface Store<T> {
  get: () => T
  set: (v: T) => void
  subscribe: (f: () => void) => () => void
}

export function createStore<T>(value: T): Store<T> {
  const listeners = new Set<() => void>()
  return {
    get: () => value,
    set: v => {
      if (Object.is(v, value)) return
      value = v
      listeners.forEach(f => f())
    },
    subscribe: f => {
      listeners.add(f)
      return () => { listeners.delete(f) }
    },
  }
}

export const useStore = <T>(s: Store<T>): T => useSyncExternalStore(s.subscribe, s.get)

// point survole sur le profil, indice dans la trace affichee
export const hovered = createStore<number | null>(null)

// autre itineraire survole dans la liste : montre en encre sur la carte
export const hot = createStore<RouteFeature | null>(null)
