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
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-scrim/50">
      <div role="dialog" aria-modal="true" aria-labelledby="zone-title" className="bg-panel border border-line rounded-lg p-5 w-80 shadow-xl">
        <h3 id="zone-title" className="text-ink font-medium mb-3">{t('zone.new')}</h3>

        <div className="flex flex-col gap-3 text-sm">
          <div>
            <label htmlFor="zone-name" className="text-ink-mute text-xs">{t('zone.name')}</label>
            <input
              value={name}
              onChange={e => setName(e.target.value)}
              placeholder={t('zone.example')}
              id="zone-name"
              maxLength={200}
              autoFocus
              className="w-full bg-raised border border-line rounded px-2 py-1 text-ink"
            />
          </div>

          <div>
            <label htmlFor="zone-type" className="text-ink-mute text-xs">{t('zone.type')}</label>
            <select
              id="zone-type"
              value={zoneType}
              onChange={e => setZoneType(e.target.value as ZoneType)}
              className="w-full bg-raised border border-line rounded px-2 py-1 text-ink"
            >
              {ZONE_TYPES.map(z => (
                <option key={z} value={z}>{t(`zone.${z}`)}</option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="zone-mult" className="text-ink-mute text-xs">{t('zone.multiplier')}</label>
            <input
              id="zone-mult"
              type="number"
              value={multiplier}
              onChange={e => setMultiplier(parseFloat(e.target.value) || 100)}
              min={1}
              max={10000}
              className="w-full bg-raised border border-line rounded px-2 py-1 text-ink"
            />
          </div>

          {error && <div role="alert" className="text-xs text-alert-ink bg-alert-tint/60 rounded p-2">{error}</div>}

          <div className="flex gap-2 mt-1">
            <button
              onClick={handleSave}
              disabled={!name.trim() || saving}
              className="flex-1 py-1.5 bg-accent hover:bg-accent-strong text-on-accent
                rounded text-xs cursor-pointer disabled:bg-control disabled:text-ink-off"
            >
              {t(saving ? 'common.saving' : 'common.save')}
            </button>
            <button
              onClick={close}
              className="flex-1 py-1.5 bg-raised hover:bg-control text-ink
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
