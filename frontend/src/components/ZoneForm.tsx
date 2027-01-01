// zone qui vient d'etre dessinee : son nom et sa nature
import { useState } from 'react'
import { t } from '../i18n'
import { useDisplay } from '../state/context'
import { reloadZones } from '../state/queries'
import { createZone, errorText } from '../api'
import type { ZoneType } from '../types'
import Win from './Win'

const ZONE_TYPES: ZoneType[] = ['forbidden', 'crevasse', 'serac', 'cornice', 'rockfall', 'custom']

export default function ZoneForm() {
  const [{ drawnZone }, setDisplay] = useDisplay()
  const [name, setName] = useState('')
  const [zoneType, setZoneType] = useState<ZoneType>('forbidden')
  const [multiplier, setMultiplier] = useState(100)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const close = () => setDisplay({ drawnZone: null })

  async function save() {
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
    <Win title={t('zone.new')} onClose={close}>
      <form onSubmit={e => { e.preventDefault(); void save() }}>
        <div className="win-body pad">
          <label className="ask"><span>{t('zone.name')}</span><input value={name} onChange={e => setName(e.target.value)} placeholder={t('zone.example')} maxLength={200} autoFocus /></label>
          <label className="ask"><span>{t('zone.type')}</span>
            <select value={zoneType} onChange={e => setZoneType(e.target.value as ZoneType)}>{ZONE_TYPES.map(z => <option key={z} value={z}>{t(`zone.${z}`)}</option>)}</select>
          </label>
          {/* une zone interdite est fermee, le multiplicateur n'y change rien */}
          {zoneType !== 'forbidden' && (
            <label className="ask"><span>{t('zone.multiplier')}</span>
              <input type="number" value={multiplier} min={1} max={10000} onChange={e => setMultiplier(parseFloat(e.target.value) || 100)} />
            </label>
          )}
          {error && <div role="alert" className="error">{error}</div>}
        </div>
        <div className="win-foot">
          <button type="button" className="btn" onClick={close}>{t('common.cancel')}</button>
          <button type="submit" className="btn go" disabled={!name.trim() || saving}>{t(saving ? 'common.saving' : 'common.save')}</button>
        </div>
      </form>
    </Win>
  )
}
