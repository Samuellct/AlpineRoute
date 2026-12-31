import { useEffect, useMemo, useReducer, type ReactNode } from 'react'
import { QueryClientProvider } from '@tanstack/react-query'
import { MT_KEY } from '../maptiler'
import { calcReducer, noCalc } from './calc'
import { CalcContext, DisplayContext, RequestContext } from './context'
import { flushDeletions } from './deletions'
import type { DisplayState } from './display'
import { loadProfile } from './profile'
import { queryClient } from './queries'
import { emptyRequest, fromHash, toHash, type RouteRequest } from './request'

const patch = <T,>(s: T, p: Partial<T>): T => ({ ...s, ...p })

const initialDisplay: DisplayState = {
  basemap: 'plan', overlays: [], is3D: !!MT_KEY, sidebarOpen: true, tab: 'calcul',
  selected: null, profileHidden: null, dialog: null, drawing: false, drawnZone: null,
}

export default function AppProvider({ children }: { children: ReactNode }) {
  const [request, setRequest] = useReducer(patch<RouteRequest>, null, () => fromHash(location.hash, emptyRequest(loadProfile())))
  const [calc, dispatchCalc] = useReducer(calcReducer, noCalc)
  const [display, setDisplay] = useReducer(patch<DisplayState>, initialDisplay)

  // l'adresse suit la demande, sans remplir l'historique du navigateur
  useEffect(() => {
    const hash = toHash(request)
    if (hash !== location.hash) history.replaceState(null, '', hash || location.pathname + location.search)
  }, [request])

  useEffect(() => {
    // lien colle dans un onglet deja ouvert
    const onHash = () => setRequest(fromHash(location.hash, emptyRequest(loadProfile())))
    const onLeave = () => { void flushDeletions() }
    window.addEventListener('hashchange', onHash)
    window.addEventListener('pagehide', onLeave)
    return () => {
      window.removeEventListener('hashchange', onHash)
      window.removeEventListener('pagehide', onLeave)
    }
  }, [])

  return (
    <QueryClientProvider client={queryClient}>
      <RequestContext value={useMemo(() => [request, setRequest] as const, [request])}>
        <CalcContext value={useMemo(() => [calc, dispatchCalc] as const, [calc])}>
          <DisplayContext value={useMemo(() => [display, setDisplay] as const, [display])}>
            {children}
          </DisplayContext>
        </CalcContext>
      </RequestContext>
    </QueryClientProvider>
  )
}
