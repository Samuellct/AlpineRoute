import { useState } from 'react'
import { t } from '../i18n'
import { useDisplay } from '../state/context'
import { reloadZones } from '../state/queries'
import { createZone, errorText } from '../api'
import { useEscape } from '../hooks/useEscape'
import type { ZoneType } from '../types'

const ZONE_TYPES: ZoneType[] = ['crevasse', 'serac', 'cornice', 'rockfall', 'forbidden', 'custom']

// monte quand une zone vient d'etre dessinee
export default function ZoneForm() {
  const [{ drawnZone }, setDisplay] = useDisplay()
  const [name, setName] = useState('')
  const [zoneType, setZoneType] = useState<ZoneType>('forbidden')
  const [multiplier, setMultiplier] = useState(100)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const close = () => setDisplay({ drawnZone: null })
  useEscape(close)

  async function handleSave() {
    if (!name.trim() || !drawnZone) return
    setSaving(true)
    setError(null)
    try {
      await createZone({
        name: name.trim(), zone_type: zoneType, cost_multiplier: multiplier, geojson: drawnZone as Record<string, unknown>, active: true,
      })
      await reloadZones()
      close()
    } catch (e) {
      setError(errorText(e))
      setSaving(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50">
      <div role="dialog" aria-modal="true" aria-labelledby="zone-title" className="bg-gray-900 border border-gray-700 rounded-lg p-5 w-80 shadow-xl">
        <h3 id="zone-title" className="text-white font-medium mb-3">{t('zone.new')}</h3>

        <div className="flex flex-col gap-3 text-sm">
          <div>
            <label htmlFor="zone-name" className="text-gray-400 text-xs">{t('zone.name')}</label>
            <input
              value={name}
              onChange={e => setName(e.target.value)}
              placeholder={t('zone.example')}
              id="zone-name"
              maxLength={200}
              autoFocus
              className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white"
            />
          </div>

          <div>
            <label htmlFor="zone-type" className="text-gray-400 text-xs">{t('zone.type')}</label>
            <select
              id="zone-type"
              value={zoneType}
              onChange={e => setZoneType(e.target.value as ZoneType)}
              className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white"
            >
              {ZONE_TYPES.map(z => (
                <option key={z} value={z}>{t(`zone.${z}`)}</option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="zone-mult" className="text-gray-400 text-xs">{t('zone.multiplier')}</label>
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
              {t(saving ? 'common.saving' : 'common.save')}
            </button>
            <button
              onClick={close}
              className="flex-1 py-1.5 bg-gray-800 hover:bg-gray-700 text-white
                rounded text-xs cursor-pointer"
            >
              {t('common.cancel')}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
