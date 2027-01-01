// reglages : niveau, puis le reste replie
import { useState } from 'react'
import { caret } from '../design/icons.json'
import { t } from '../i18n'
import { useActions } from '../state/actions'
import { useRequest } from '../state/context'
import type { HikerProfile } from '../types'
import Icon from './Icon'
import LevelFields from './LevelFields'
import Panel from './Panel'
import ZoneList from './ZoneList'

export default function Settings() {
  const [{ params, profile }, setRequest] = useRequest()
  const { changeProfile, reset } = useActions()
  const [more, setMore] = useState(false)
  if (!profile) return null
  return (
    <Panel title={t('settings.title')}>
      <LevelFields decided value={profile} onChange={p => changeProfile(p as HikerProfile)} />
      <button type="button" className="opt opt-line w-full" aria-expanded={more} onClick={() => setMore(!more)}>
        <span className="grow text-left">{t('settings.more')}</span><Icon icon={caret} size={14} className="turn" />
      </button>
      {more && <>
        <label className="opt"><span className="grow">{t('form.acclimatized')}</span>
          <input type="checkbox" role="switch" checked={params.acclimatized} onChange={e => setRequest({ params: { ...params, acclimatized: e.target.checked } })} />
        </label>
        <label className="opt ask-line"><span className="grow">{t('form.alternatives')}</span>
          <select value={params.n_alternatives} onChange={e => setRequest({ params: { ...params, n_alternatives: +e.target.value } })}>
            {[0, 1, 2, 3, 4, 5].map(n => <option key={n} value={n}>{n || t('common.none')}</option>)}
          </select>
        </label>
        <button type="button" className="btn edge" onClick={reset}>{t('form.reset')}</button>
      </>}
      <ZoneList />
    </Panel>
  )
}
