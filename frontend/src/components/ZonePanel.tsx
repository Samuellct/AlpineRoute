/* zones de danger dans l'onglet calcul*/
import { useEffect, useState } from 'react'
import { useApp } from '../context'
import { fetchZones, deleteZone, errorText } from '../api'
import type { ZoneType } from '../types'

// labels FR pour les types
const ZONE_LABELS: Record<ZoneType, string> = {
  crevasse: 'Crevasse',
  serac: 'Sérac',
  cornice: 'Corniche',
  rockfall: 'Chute de pierres',
  forbidden: 'Interdit',
  custom: 'Personnalisé',
}

export default function ZonePanel() {
  const { state, dispatch } = useApp()
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    fetchZones()
      .then(zones => dispatch({ type: 'SET_ZONES', zones }))
      .catch(e => setError(errorText(e)))
  }, [dispatch])

  async function handleDelete(id: number) {
    try {
      await deleteZone(id)
      dispatch({ type: 'REMOVE_ZONE', id })
      setError(null)
    } catch (e) {
      setError(errorText(e))
    }
  }

  function toggleDraw() {
    dispatch({ type: 'SET_DRAWING_MODE', active: !state.drawingMode })
  }

  return (
    <div>
      <h3 className="text-xs text-gray-400 mb-2 uppercase tracking-wider">
        Zones de danger
      </h3>

      <button
        onClick={toggleDraw}
        className={`w-full py-1.5 text-xs rounded cursor-pointer mb-2
          ${state.drawingMode
            ? 'bg-red-600/80 hover:bg-red-500 text-white'
            : 'bg-gray-800 hover:bg-gray-700 text-white'
          }`}
      >
        {state.drawingMode ? 'Annuler dessin' : 'Dessiner zone'}
      </button>

      {state.drawingMode && (
        <p className="text-xs text-yellow-400/80 mb-2">
          Double-clic pour terminer
        </p>
      )}

      {error && <div role="alert" className="text-xs text-red-300 bg-red-900/30 rounded p-2 mb-2">{error}</div>}

      {state.zones.length === 0 && !error && (
        <p className="text-xs text-gray-400">Aucune zone</p>
      )}

      {state.zones.map(z => (
        <div
          key={z.id}
          className="flex justify-between items-center py-1 text-sm"
        >
          <div className="flex-1 truncate">
            <span className="text-white">{z.name}</span>
            <span className="text-gray-400 ml-1.5 text-xs">
              {ZONE_LABELS[z.zone_type as ZoneType] ?? z.zone_type}
            </span>
          </div>
          <button
            onClick={() => handleDelete(z.id)}
            aria-label={`Supprimer ${z.name}`}
            className="text-xs text-gray-400 hover:text-red-400 cursor-pointer ml-2"
          >
            suppr.
          </button>
        </div>
      ))}
    </div>
  )
}
