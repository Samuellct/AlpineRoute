// itineraires deja calcules
import { useState } from 'react'
import { trash } from '../design/icons.json'
import { errorText } from '../api'
import { formatDate, formatMeters } from '../format'
import { t } from '../i18n'
import { tripPoints } from '../place'
import { remove } from '../state/deletions'
import { useRoutes } from '../state/queries'
import { useOpenRoute } from '../state/saved'
import Icon from './Icon'

export default function HistoryList() {
  const openRoute = useOpenRoute()
  const routes = useRoutes()
  const [failed, setFailed] = useState<string | null>(null)
  const error = failed ?? (routes.error && errorText(routes.error))

  if (routes.isPending) return <p role="status" className="line mute">{t('common.loading')}</p>
  return <>
    {error && <div role="alert" className="error">{error}</div>}
    {!error && !routes.data?.length && <p className="line mute">{t('history.empty')}</p>}
    <ul>
      {routes.data?.map(r => {
        const name = r.name || tripPoints(r)
        return (
          <li key={r.id} className="row">
            <button type="button" className="line grow" onClick={() => openRoute(r.id).catch(e => setFailed(errorText(e)))}>
              <span className="grow">
                <span className="cut-text block-text">{name}</span>
                <span className="small cut-text block-text">
                  {[r.distance_m && formatMeters(r.distance_m), r.dplus_m != null && t('popup.climb', { m: Math.round(r.dplus_m) }), formatDate(r.created_at)].filter(Boolean).join(', ')}
                </span>
              </span>
            </button>
            <button type="button" className="icon-btn mute" aria-label={t('common.deleteNamed', { name })} onClick={() => remove('route', r.id, name)}><Icon icon={trash} size={17} /></button>
          </li>
        )
      })}
    </ul>
  </>
}
