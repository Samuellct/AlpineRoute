// credits de ce qui est affiche, et la liste complete des donnees
import { lazy, Suspense, useState } from 'react'
import { t } from '../i18n'
import '../i18nMore'
import { useCalc, useDisplay } from '../state/context'
import type { BasemapId } from '../types'

const OSM = { name: '© OpenStreetMap', href: 'https://www.openstreetmap.org/copyright' }
const COPERNICUS = { name: '© Copernicus', href: 'https://doi.org/10.5270/ESA-c5d3d65' }
const IGN = { name: '© IGN', href: 'https://geoservices.ign.fr/' }

const SourcesDialog = lazy(() => import('./SourcesDialog'))

export default function Attribution({ shown }: { shown: BasemapId | null }) {
  const [{ result }] = useCalc()
  const [{ is3D, overlays }] = useDisplay()
  const [open, setOpen] = useState(false)
  const credits = [
    // le fond OSM porte les glaciers et les courbes de l'IGN, et l'ombrage du relief
    ...(shown === 'osm' ? [OSM, IGN, COPERNICUS] : [IGN]),
    ...(is3D ? [COPERNICUS] : []),
    // itineraire calcule sur les sentiers OSM
    ...(result ? [OSM] : []),
    ...(overlays.includes('slopes') ? [IGN] : []),
  ].filter((c, i, all) => all.indexOf(c) === i)
  return (
    <>
      <div data-testid="attribution" className="credit">
        {credits.map(c => <a key={c.name} href={c.href} target="_blank" rel="noreferrer" >{c.name}</a>)}
        <button onClick={() => setOpen(true)} type="button" className="link">{t('sources.title')}</button>
      </div>
      {open && <Suspense><SourcesDialog onClose={() => setOpen(false)} /></Suspense>}
    </>
  )
}
