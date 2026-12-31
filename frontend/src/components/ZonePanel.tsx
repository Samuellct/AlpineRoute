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
      <h3 className="text-xs text-gray-400 mb-2 uppercase tracking-wider">
        {t('zone.title')}
      </h3>

      <button
        onClick={() => setDisplay({ drawing: !drawing })}
        className={`w-full py-1.5 text-xs rounded cursor-pointer mb-2
          ${drawing
            ? 'bg-red-600/80 hover:bg-red-500 text-white'
            : 'bg-gray-800 hover:bg-gray-700 text-white'
          }`}
      >
        {t(drawing ? 'zone.cancelDraw' : 'zone.draw')}
      </button>

      {drawing && (
        <p className="text-xs text-yellow-400/80 mb-2">
          {t('zone.drawHint')}
        </p>
      )}

      {error && <div role="alert" className="text-xs text-red-300 bg-red-900/30 rounded p-2 mb-2">{errorText(error)}</div>}

      {zones?.length === 0 && (
        <p className="text-xs text-gray-400">{t('zone.none')}</p>
      )}

      {zones?.map(z => (
        <div
          key={z.id}
          className="flex justify-between items-center py-1 text-sm"
        >
          <div className="flex-1 truncate">
            <span className="text-white">{z.name}</span>
            <span className="text-gray-400 ml-1.5 text-xs">
              {t(`zone.${z.zone_type}` as TextKey)}
            </span>
          </div>
          <button
            onClick={() => remove('zone', z.id, z.name)}
            aria-label={t('common.deleteNamed', { name: z.name })}
            className="text-xs text-gray-400 hover:text-red-400 cursor-pointer ml-2"
          >
            {t('common.delete')}
          </button>
        </div>
      ))}
    </div>
  )
}
