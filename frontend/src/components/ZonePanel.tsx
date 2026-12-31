/* zones de danger dans l'onglet calcul*/
import { errorText } from '../api'
import { t, type TextKey } from '../i18n'
import { useDisplay } from '../state/context'
import { remove } from '../state/deletions'
import { useZones } from '../state/queries'

export default function ZonePanel() {
  const [{ drawing }, setDisplay] = useDisplay()
  const { data: zones, error } = useZones()

  return (
    <div>
      <h3 className="text-xs text-ink-mute mb-2 uppercase tracking-wider">
        {t('zone.title')}
      </h3>

      <button
        onClick={() => setDisplay({ drawing: !drawing })}
        className={`w-full py-1.5 text-xs rounded cursor-pointer mb-2
          ${drawing
            ? 'bg-alert hover:bg-alert text-on-accent'
            : 'bg-raised hover:bg-control text-ink'
          }`}
      >
        {t(drawing ? 'zone.cancelDraw' : 'zone.draw')}
      </button>

      {drawing && (
        <p className="text-xs text-late mb-2">
          {t('zone.drawHint')}
        </p>
      )}

      {error && <div role="alert" className="text-xs text-alert-ink bg-alert-tint/60 rounded p-2 mb-2">{errorText(error)}</div>}

      {zones?.length === 0 && (
        <p className="text-xs text-ink-mute">{t('zone.none')}</p>
      )}

      {zones?.map(z => (
        <div
          key={z.id}
          className="flex justify-between items-center py-1 text-sm"
        >
          <div className="flex-1 truncate">
            <span className="text-ink">{z.name}</span>
            <span className="text-ink-mute ml-1.5 text-xs">
              {t(`zone.${z.zone_type}` as TextKey)}
            </span>
          </div>
          <button
            onClick={() => remove('zone', z.id, z.name)}
            aria-label={t('common.deleteNamed', { name: z.name })}
            className="text-xs text-ink-mute hover:text-alert-ink cursor-pointer ml-2"
          >
            {t('common.delete')}
          </button>
        </div>
      ))}
    </div>
  )
}
