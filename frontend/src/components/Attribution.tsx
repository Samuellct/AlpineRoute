// credits de ce qui est affiche, et la liste complete des donnees
import { useState } from 'react'
import { useApp } from '../context'
import { MT_KEY } from '../maptiler'
import { useEscape } from '../hooks/useEscape'

const OSM = { label: '© OpenStreetMap', href: 'https://www.openstreetmap.org/copyright' }
const MAPTILER = { label: '© MapTiler', href: 'https://www.maptiler.com/copyright/' }
const IGN = { label: '© IGN', href: 'https://geoservices.ign.fr/' }

const SOURCES = [
  { name: 'OpenStreetMap', title: 'Sentiers et obstacles', license: 'ODbL', href: OSM.href },
  { name: 'IGN', title: 'Relief, glaciers, occupation du sol, espaces protégés, fonds de carte', license: 'Etalab 2.0', href: IGN.href },
  { name: 'ESA WorldCover', title: 'Occupation du sol hors de France', license: 'CC BY 4.0', href: 'https://esa-worldcover.org/' },
  { name: 'Copernicus GLO-30', title: 'Relief hors de France', license: '© DLR, Airbus, UE, ESA', href: 'https://doi.org/10.5270/ESA-c5d3d65' },
  { name: 'RGI 7.0', title: 'Glaciers hors de France', license: 'CC BY 4.0', href: 'https://doi.org/10.5067/f6jmovy5navz' },
  { name: 'Natura 2000, MASE', title: 'Espaces protégés en Italie', license: 'CC BY 4.0', href: 'https://www.mase.gov.it/pagina/schede-e-cartografie' },
  { name: 'Nominatim', title: 'Recherche de lieu', license: 'ODbL', href: 'https://nominatim.org/' },
]

function SourcesDialog({ onClose }: { onClose: () => void }) {
  useEscape(onClose)
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-labelledby="sources-title"
        className="w-full max-w-md max-h-full overflow-y-auto rounded-lg bg-gray-900 border border-gray-700 p-4 flex flex-col gap-3 text-sm text-white"
        onClick={e => e.stopPropagation()}>
        <h2 id="sources-title" className="text-base font-semibold">Sources</h2>
        <ul className="flex flex-col divide-y divide-gray-700">
          {SOURCES.map(s => (
            <li key={s.name} className="py-2 flex justify-between gap-4">
              <div>
                <a href={s.href} target="_blank" rel="noreferrer" className="font-medium underline">{s.name}</a>
                <div className="text-gray-300">{s.title}</div>
              </div>
              <span className="text-gray-300 text-right shrink-0">{s.license}</span>
            </li>
          ))}
        </ul>
        <button autoFocus onClick={onClose}
          className="w-full py-2 rounded font-medium bg-gray-700 hover:bg-gray-600 cursor-pointer">Fermer</button>
      </div>
    </div>
  )
}

export default function Attribution() {
  const { state } = useApp()
  const [open, setOpen] = useState(false)
  const global = state.basemap.includes('global')
  const credits = [
    ...(global ? [MAPTILER] : [IGN]),
    ...(!global && state.is3D && MT_KEY ? [MAPTILER] : []),
    // sentiers du fond maptiler, ou itineraire calcule dessus
    ...(global || state.routeResult ? [OSM] : []),
    ...(global && state.activeOverlays.includes('slopes') ? [IGN] : []),
  ]
  return (
    <>
      <div data-testid="attribution"
        className="absolute bottom-0 right-0 z-10 flex gap-2 px-2 py-0.5 bg-white/85 text-gray-900 text-[11px] rounded-tl">
        {credits.map(c => <a key={c.label} href={c.href} target="_blank" rel="noreferrer" className="hover:underline">{c.label}</a>)}
        <button onClick={() => setOpen(true)} className="underline cursor-pointer">Sources</button>
      </div>
      {open && <SourcesDialog onClose={() => setOpen(false)} />}
    </>
  )
}
