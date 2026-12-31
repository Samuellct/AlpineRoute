// credits de ce qui est affiche, et la liste complete des donnees
import { useState } from 'react'
import { t } from '../i18n'
import { useCalc, useDisplay } from '../state/context'
import { useEscape } from '../hooks/useEscape'
import type { BasemapId } from '../types'

const OSM = { name: '© OpenStreetMap', href: 'https://www.openstreetmap.org/copyright' }
const COPERNICUS = { name: '© Copernicus', href: 'https://doi.org/10.5270/ESA-c5d3d65' }
const IGN = { name: '© IGN', href: 'https://geoservices.ign.fr/' }

const SOURCES = [
  { name: 'OpenStreetMap', use: t('sources.osm'), license: 'ODbL', href: OSM.href },
  { name: 'IGN', use: t('sources.ign'), license: 'Etalab 2.0', href: IGN.href },
  { name: 'ESA WorldCover', use: t('sources.worldcover'), license: 'CC BY 4.0', href: 'https://esa-worldcover.org/' },
  { name: 'Copernicus GLO-30', use: t('sources.copernicus'), license: '© DLR, Airbus, UE, ESA', href: 'https://doi.org/10.5270/ESA-c5d3d65' },
  { name: 'RGI 7.0', use: t('sources.rgi'), license: 'CC BY 4.0', href: 'https://doi.org/10.5067/f6jmovy5navz' },
  { name: 'Natura 2000, MASE', use: t('sources.mase'), license: 'CC BY 4.0', href: 'https://www.mase.gov.it/pagina/schede-e-cartografie' },
  { name: 'Nominatim', use: t('sources.nominatim'), license: 'ODbL', href: 'https://nominatim.org/' },
]

function SourcesDialog({ onClose }: { onClose: () => void }) {
  useEscape(onClose)
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-labelledby="sources-title"
        className="w-full max-w-md max-h-full overflow-y-auto rounded-lg bg-gray-900 border border-gray-700 p-4 flex flex-col gap-3 text-sm text-white"
        onClick={e => e.stopPropagation()}>
        <h2 id="sources-title" className="text-base font-semibold">{t('sources.title')}</h2>
        <ul className="flex flex-col divide-y divide-gray-700">
          {SOURCES.map(s => (
            <li key={s.name} className="py-2 flex justify-between gap-4">
              <div>
                <a href={s.href} target="_blank" rel="noreferrer" className="font-medium underline">{s.name}</a>
                <div className="text-gray-300">{s.use}</div>
              </div>
              <span className="text-gray-300 text-right shrink-0">{s.license}</span>
            </li>
          ))}
        </ul>
        <button autoFocus onClick={onClose}
          className="w-full py-2 rounded font-medium bg-gray-700 hover:bg-gray-600 cursor-pointer">{t('common.close')}</button>
      </div>
    </div>
  )
}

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
      <div data-testid="attribution"
        className="absolute bottom-0 right-0 z-10 flex gap-2 px-2 py-0.5 bg-white/85 text-gray-900 text-[11px] rounded-tl">
        {credits.map(c => <a key={c.name} href={c.href} target="_blank" rel="noreferrer" className="hover:underline">{c.name}</a>)}
        <button onClick={() => setOpen(true)} className="underline cursor-pointer">{t('sources.title')}</button>
      </div>
      {open && <SourcesDialog onClose={() => setOpen(false)} />}
    </>
  )
}
