// donnees du serveur : historique, zones, calques
import { QueryClient, useQuery } from '@tanstack/react-query'
import { deleteRoute, deleteZone, fetchMapFiles, fetchRoutes, fetchSegments, fetchTraces, fetchZones } from '../api'
import { ApiError } from '../api/errors'
import type { RouteSummary, UserZone } from '../types'
import { deletions, isDeleted, onDelete } from './deletions'
import { useStore } from './store'

export const queryClient = new QueryClient({
  // une erreur se montre tout de suite, l'utilisateur relance
  defaultOptions: { queries: { retry: false, refetchOnWindowFocus: false } },
})

const ROUTES = ['routes']
const ZONES = ['zones']

export function useRoutes() {
  const gone = useStore(deletions)
  const query = useQuery({ queryKey: ROUTES, queryFn: fetchRoutes })
  return { ...query, data: query.data?.filter(r => !isDeleted(gone, 'route', r.id)) }
}

export function useZones() {
  const gone = useStore(deletions)
  const query = useQuery({ queryKey: ZONES, queryFn: fetchZones, staleTime: Infinity })
  return { ...query, data: query.data?.filter(z => !isDeleted(gone, 'zone', z.id)) }
}

export const reloadZones = () => queryClient.invalidateQueries({ queryKey: ZONES })

onDelete(async ({ kind, id }) => {
  try {
    await (kind === 'route' ? deleteRoute(id) : deleteZone(id))
  } catch (e) {
    // deja parti : c'est ce qu'on voulait
    if (!(e instanceof ApiError && e.code === `${kind}_not_found`)) throw e
  }
  queryClient.setQueryData<(RouteSummary | UserZone)[]>(kind === 'route' ? ROUTES : ZONES, list => list?.filter(x => x.id !== id))
})

export const useMapFiles = () => useQuery({ queryKey: ['map'], queryFn: fetchMapFiles, staleTime: Infinity }).data

// calques qui ne changent pas pendant une visite
export const loadTraces = () => queryClient.fetchQuery({ queryKey: ['traces'], queryFn: fetchTraces, staleTime: Infinity })
export const loadSegments = () => queryClient.fetchQuery({ queryKey: ['segments'], queryFn: fetchSegments, staleTime: Infinity })
