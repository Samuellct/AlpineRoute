// zones a eviter : dessinees sur la carte, ou nees d'un passage ecarte
import { errorText } from '../api'
import { polygon, trash, zone as icon } from '../design/icons.json'
import { zone as colors } from '../design/lines.gen.json'
import { t } from '../i18n'
import { useDisplay } from '../state/context'
import { remove } from '../state/deletions'
import { useZones } from '../state/queries'
import type { ZoneType } from '../types'
import Icon from './Icon'

export default function ZoneList() {
  const [, setDisplay] = useDisplay()
  const { data: zones, error } = useZones()
  return (
    <section className="group opt-line zones" aria-label={t('zone.title')}>
      <h3 className="small">{t('zone.title')}</h3>
      {error && <div role="alert" className="error">{errorText(error)}</div>}
      {zones?.length === 0 && <p className="mute">{t('zone.none')}</p>}
      <ul>
        {zones?.map(z => (
          <li key={z.id} className="opt">
            <Icon icon={icon} size={17} color={colors[z.zone_type as ZoneType] ?? colors.custom} />
            <span className="grow"><span className="cut-text block-text">{z.name}</span><span className="small">{t(`zone.${z.zone_type as ZoneType}`)}</span></span>
            <button type="button" className="icon-btn mute" aria-label={t('common.deleteNamed', { name: z.name })} onClick={() => remove('zone', z.id, z.name)}><Icon icon={trash} size={17} /></button>
          </li>
        ))}
      </ul>
      <button type="button" className="btn edge" onClick={() => setDisplay({ drawing: true, placing: null, panel: null })}><Icon icon={polygon} />{t('zone.draw')}</button>
    </section>
  )
}
