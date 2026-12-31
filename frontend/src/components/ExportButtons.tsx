// export GPX (ecrit par le serveur), et GeoJSON en mode dev
import { useState } from 'react'
import { useStale } from '../state/actions'
import { useCalc, useDisplay } from '../state/context'
import { selectedIndex } from '../state/display'
import { getSelectedRoute } from '../types'
import { errorText, exportGPX } from '../api'
import { t } from '../i18n'

function save(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

export default function ExportButtons() {
  const [{ result }] = useCalc()
  const [display] = useDisplay()
  const stale = useStale()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const route = getSelectedRoute(result, selectedIndex(display, result))
  if (!result || !route) return null

  const p = route.properties
  const suffix = p.rank > 1 ? `_alt${p.rank - 1}` : ''
  const baseName = `AlpineRoute_${p.distance_km}km_D+${p.dplus_m}m${suffix}`

  async function handleGPX() {
    setBusy(true)
    setError(null)
    try {
      save(await exportGPX(result!, route!, p.variant_name ?? baseName, stale), `${baseName}.gpx`)
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  function handleGeoJSON() {
    const fc = { type: 'FeatureCollection', ...(stale && { stale: true }), features: [route] }
    save(new Blob([JSON.stringify(fc, null, 2)], { type: 'application/geo+json' }), `${baseName}.geojson`)
  }

  const button = 'flex-1 py-1.5 text-xs bg-raised hover:bg-control rounded cursor-pointer disabled:cursor-default disabled:text-ink-mute'
  return (
    <div className="flex flex-col gap-2">
      <p className="text-xs text-ink-soft">{t('export.notice')}</p>
      <div className="flex gap-2">
        <button onClick={handleGPX} disabled={busy} className={button}>
          {t(stale ? 'export.gpxStale' : 'export.gpx')}
        </button>
        {!!result.dev_layers?.length && (
          <button onClick={handleGeoJSON} className={button}>
            {t(stale ? 'export.geojsonStale' : 'export.geojson')}
          </button>
        )}
      </div>
      {error && <div role="alert" className="text-xs text-alert-ink bg-alert-tint/60 rounded p-2">{error}</div>}
    </div>
  )
}
