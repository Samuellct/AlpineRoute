import { useState } from 'react'
import { useApp } from '../context'
import { createZone, errorText } from '../api'
import { useEscape } from '../hooks/useEscape'
import type { ZoneType, ZoneCreate } from '../types'

const ZONE_TYPE_OPTIONS: { value: ZoneType; label: string }[] = [
  { value: 'crevasse', label: 'Crevasse' },
  { value: 'serac', label: 'Sérac' },
  { value: 'cornice', label: 'Corniche' },
  { value: 'rockfall', label: 'Chute de pierres' },
  { value: 'forbidden', label: 'Interdit' },
  { value: 'custom', label: 'Personnalisé' },
]

export default function ZoneForm() {
  const { state, dispatch } = useApp()
  const [name, setName] = useState('')
  const [zoneType, setZoneType] = useState<ZoneType>('forbidden')
  const [multiplier, setMultiplier] = useState(100)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  useEscape(() => { if (state.zoneFormOpen) handleClose() })

  if (!state.zoneFormOpen) return null

  async function handleSave() {
    if (!name.trim() || !state.pendingZoneGeojson) return
    setSaving(true)
    setError(null)
    try {
      const payload: ZoneCreate & { cost_multiplier: number } = {
        name: name.trim(),
        zone_type: zoneType,
        cost_multiplier: multiplier,
        geojson: state.pendingZoneGeojson as Record<string, unknown>,
        active: true,
      }
      const id = await createZone(payload)
      dispatch({
        type: 'ADD_ZONE',
        zone: { ...payload, id, active: 1, created_at: '' },
      })
      handleClose()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setSaving(false)
    }
  }

  function handleClose() {
    dispatch({ type: 'SET_ZONE_FORM_OPEN', open: false })
    dispatch({ type: 'SET_PENDING_ZONE', geojson: null })
    setName('')
    setZoneType('forbidden')
    setMultiplier(100)
    setError(null)
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50">
      <div role="dialog" aria-modal="true" aria-labelledby="zone-title" className="bg-gray-900 border border-gray-700 rounded-lg p-5 w-80 shadow-xl">
        <h3 id="zone-title" className="text-white font-medium mb-3">Nouvelle zone</h3>

        <div className="flex flex-col gap-3 text-sm">
          <div>
            <label htmlFor="zone-name" className="text-gray-400 text-xs">Nom</label>
            <input
              value={name}
              onChange={e => setName(e.target.value)}
              placeholder="Crevasses du Géant"
              id="zone-name"
              maxLength={200}
              autoFocus
              className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white"
            />
          </div>

          <div>
            <label htmlFor="zone-type" className="text-gray-400 text-xs">Type</label>
            <select
              id="zone-type"
              value={zoneType}
              onChange={e => setZoneType(e.target.value as ZoneType)}
              className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white"
            >
              {ZONE_TYPE_OPTIONS.map(o => (
                <option key={o.value} value={o.value}>{o.label}</option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="zone-mult" className="text-gray-400 text-xs">Multiplicateur de coût</label>
            <input
              id="zone-mult"
              type="number"
              value={multiplier}
              onChange={e => setMultiplier(parseFloat(e.target.value) || 100)}
              min={1}
              max={10000}
              className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white"
            />
          </div>

          {error && <div role="alert" className="text-xs text-red-300 bg-red-900/30 rounded p-2">{error}</div>}

          <div className="flex gap-2 mt-1">
            <button
              onClick={handleSave}
              disabled={!name.trim() || saving}
              className="flex-1 py-1.5 bg-green-600 hover:bg-green-500 text-white
                rounded text-xs cursor-pointer disabled:bg-gray-700 disabled:text-gray-500"
            >
              {saving ? 'Sauvegarde...' : 'Sauvegarder'}
            </button>
            <button
              onClick={handleClose}
              className="flex-1 py-1.5 bg-gray-800 hover:bg-gray-700 text-white
                rounded text-xs cursor-pointer"
            >
              Annuler
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
