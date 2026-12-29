// historique -liste des routes calc
import { useEffect, useCallback, useState } from 'react'
import { useApp } from '../context'
import { fetchRouteHistory, fetchRouteDetail, deleteRoute, errorText } from '../api'

export default function HistoryPanel() {
  const { state, dispatch } = useApp()
  const [error, setError] = useState<string | null>(null)

  const loadHistory = useCallback(() => {
    dispatch({ type: 'HISTORY_LOADING' })
    return fetchRouteHistory(50, 0)
      .then(routes => {
        dispatch({ type: 'HISTORY_LOADED', routes })
        setError(null)
      })
      .catch(e => {
        dispatch({ type: 'HISTORY_LOADED', routes: [] })
        setError(errorText(e))
      })
  }, [dispatch])

  // charger la liste au mount et a chaque switch
  useEffect(() => {
    if (state.activeTab !== 'historique') return
    loadHistory()
  }, [state.activeTab, loadHistory])

  async function handleLoad(id: number) {
    try {
      const detail = await fetchRouteDetail(id)
      dispatch({ type: 'LOAD_HISTORY_ROUTE', detail })
    } catch (e) {
      setError(errorText(e))
    }
  }

  async function handleDelete(id: number) {
    try {
      await deleteRoute(id)
      // refresh la liste
      loadHistory()
    } catch (e) {
      setError(errorText(e))
    }
  }

  if (state.historyLoading) {
    return <div className="text-gray-400 text-sm py-4">Chargement...</div>
  }

  const alert = error && <div role="alert" className="text-xs text-red-300 bg-red-900/30 rounded p-2">{error}</div>

  if (state.historyRoutes.length === 0) {
    return alert || <div className="text-gray-400 text-sm py-4">Aucune route sauvegardée</div>
  }

  return (
    <div className="flex flex-col gap-2">
      {alert}
      {state.historyRoutes.map(r => {
        const dist = r.distance_m ? (r.distance_m / 1000).toFixed(1) : '?'
        const dplus = r.dplus_m ? Math.round(r.dplus_m) : '?'
        const date = r.created_at?.split('T')[0] || ''
        const name = r.name || `Route #${r.id}`

        return (
          <div
            key={r.id}
            className="bg-gray-800/80 rounded p-2.5 hover:bg-gray-700/80 transition-colors"
          >
            <div className="flex justify-between items-start mb-1">
              <button
                onClick={() => handleLoad(r.id)}
                className="text-sm font-medium text-white hover:text-green-400
                  cursor-pointer text-left flex-1 truncate"
              >
                {name}
              </button>
              <button
                onClick={() => handleDelete(r.id)}
                aria-label={`Supprimer ${name}`}
                className="text-xs text-gray-400 hover:text-red-400 cursor-pointer ml-2 shrink-0"
              >
                suppr.
              </button>
            </div>
            <div className="flex gap-3 text-xs text-gray-400">
              <span>{dist} km</span>
              <span>D+{dplus}m</span>
              <span>{date}</span>
            </div>
          </div>
        )
      })}
    </div>
  )
}
