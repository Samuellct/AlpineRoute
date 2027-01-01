// boutons de la carte : calques, zoom, relief, et le nord quand la vue est tournee
import { useEffect, useState } from 'react'
import type { Map } from 'maplibre-gl'
import { minus, north, plus, stack } from '../design/icons.json'
import { useNarrow } from '../hooks/useNarrow'
import { t } from '../i18n'
import { useDisplay } from '../state/context'
import Icon from './Icon'

export default function Controls({ map, relief }: { map: Map; relief: boolean }) {
  const [{ panel, is3D }, setDisplay] = useDisplay()
  const narrow = useNarrow()
  const [bearing, setBearing] = useState(0)
  useEffect(() => {
    const look = () => setBearing(Math.round(map.getBearing()))
    map.on('rotate', look)
    return () => { map.off('rotate', look) }
  }, [map])

  return (
    <div className="ctl surface">
      <button type="button" className="icon-btn" aria-label={t('basemap.overlays')} aria-expanded={panel === 'layers'}
        onClick={() => setDisplay({ panel: panel === 'layers' ? null : 'layers' })}><Icon icon={stack} /></button>
      {!narrow && <>
        <button type="button" className="icon-btn" aria-label={t('map.zoomIn')} onClick={() => map.zoomIn()}><Icon icon={plus} /></button>
        <button type="button" className="icon-btn" aria-label={t('map.zoomOut')} onClick={() => map.zoomOut()}><Icon icon={minus} /></button>
      </>}
      <button type="button" className={`icon-btn three-d ${is3D ? 'bg-layer text-panel' : ''}`} aria-label={t('form.relief')} aria-pressed={is3D} disabled={!relief}
        onClick={() => setDisplay({ is3D: !is3D })}>{t('map.threeD')}</button>
      {bearing !== 0 && (
        <button type="button" className="icon-btn" aria-label={t('map.north')} onClick={() => map.easeTo({ bearing: 0, duration: 250 })}>
          <span style={{ transform: `rotate(${-bearing}deg)` }}><Icon icon={north} /></span>
        </button>
      )}
    </div>
  )
}
