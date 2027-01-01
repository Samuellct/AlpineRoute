// liste complete des donnees, ouverte depuis les credits de la carte
import { t } from '../i18n'
import '../i18nMore'
import Win from './Win'

const SOURCES = [
  { name: 'OpenStreetMap', use: t('sources.osm'), license: 'ODbL', href: 'https://www.openstreetmap.org/copyright' },
  { name: 'IGN', use: t('sources.ign'), license: 'Etalab 2.0', href: 'https://geoservices.ign.fr/' },
  { name: 'ESA WorldCover', use: t('sources.worldcover'), license: 'CC BY 4.0', href: 'https://esa-worldcover.org/' },
  { name: 'Copernicus GLO-30', use: t('sources.copernicus'), license: '© DLR, Airbus, UE, ESA', href: 'https://doi.org/10.5270/ESA-c5d3d65' },
  { name: 'Copernicus Sentinel-2', use: t('sources.sentinel'), license: t('sources.sentinelTerms'), href: 'https://dataspace.copernicus.eu/' },
  { name: 'RGI 7.0', use: t('sources.rgi'), license: 'CC BY 4.0', href: 'https://doi.org/10.5067/f6jmovy5navz' },
  { name: 'Natura 2000, MASE', use: t('sources.mase'), license: 'CC BY 4.0', href: 'https://www.mase.gov.it/pagina/schede-e-cartografie' },
  { name: 'Nominatim', use: t('sources.nominatim'), license: 'ODbL', href: 'https://nominatim.org/' },
]

export default function SourcesDialog({ onClose }: { onClose: () => void }) {
  return (
    <Win title={t('sources.title')} onClose={onClose}>
      <ul className="win-body divide-y divide-line">
        {SOURCES.map(s => (
          <li key={s.name} className="py-2 flex justify-between gap-4">
            <div>
              <a href={s.href} target="_blank" rel="noreferrer" className="link font-medium">{s.name}</a>
              <div className="text-ink-soft">{s.use}</div>
            </div>
            <span className="text-ink-soft text-right shrink-0">{s.license}</span>
          </li>
        ))}
      </ul>
      <div className="win-foot"><span /><button type="button" className="btn edge" onClick={onClose}>{t('common.close')}</button></div>
    </Win>
  )
}
