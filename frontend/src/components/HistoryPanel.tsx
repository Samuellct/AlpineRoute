// historique : liste des itineraires calcules
import { useState } from 'react'
import { errorText } from '../api'
import { t } from '../i18n'
import { useActions } from '../state/actions'
import { remove } from '../state/deletions'
import { useRoutes } from '../state/queries'

export default function HistoryPanel() {
  const { openRoute } = useActions()
  const routes = useRoutes()
  const [failed, setFailed] = useState<string | null>(null)
  const error = failed ?? (routes.error && errorText(routes.error))

  if (routes.isPending) return <div className="text-gray-400 text-sm py-4">{t('common.loading')}</div>

  const alert = error && <div role="alert" className="text-xs text-red-300 bg-red-900/30 rounded p-2">{error}</div>
  if (!routes.data?.length) {
    return alert || <div className="text-gray-400 text-sm py-4">{t('history.empty')}</div>
  }

  return (
    <div className="flex flex-col gap-2">
      {alert}
      {routes.data.map(r => {
        const name = r.name || t('history.unnamed', { id: r.id })
        return (
          <div
            key={r.id}
            className="bg-gray-800/80 rounded p-2.5 hover:bg-gray-700/80 transition-colors"
          >
            <div className="flex justify-between items-start mb-1">
              <button
                onClick={() => openRoute(r.id).catch(e => setFailed(errorText(e)))}
                className="text-sm font-medium text-white hover:text-green-400
                  cursor-pointer text-left flex-1 truncate"
              >
                {name}
              </button>
              <button
                onClick={() => remove('route', r.id, name)}
                aria-label={t('common.deleteNamed', { name })}
                className="text-xs text-gray-400 hover:text-red-400 cursor-pointer ml-2 shrink-0"
              >
                {t('common.delete')}
              </button>
            </div>
            <div className="flex gap-3 text-xs text-gray-400">
              <span>{r.distance_m ? (r.distance_m / 1000).toFixed(1) : '?'} km</span>
              <span>{t('popup.climb', { m: r.dplus_m ? Math.round(r.dplus_m) : '?' })}</span>
              <span>{r.created_at.split('T')[0]}</span>
            </div>
          </div>
        )
      })}
    </div>
  )
}
