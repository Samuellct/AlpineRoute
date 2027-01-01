// reglages : niveau, puis le reste replie
import { useState } from 'react'
import { caret } from '../design/icons.json'
import { t } from '../i18n'
import { useActions } from '../state/actions'
import { useRequest } from '../state/context'
import { saveParams } from '../state/request'
import type { HikerProfile, RouteParams } from '../types'
import FineFields, { Pick, Switch } from './FineFields'
import Icon from './Icon'
import LevelFields from './LevelFields'
import Panel from './Panel'
import ZoneList from './ZoneList'

export default function Settings() {
  const [{ params, profile }, setRequest] = useRequest()
  const { changeProfile, reset } = useActions()
  const [more, setMore] = useState(false)
  if (!profile) return null
  const setParams = (p: Partial<RouteParams>) => {
    const next = { ...params, ...p }
    saveParams(next)
    setRequest({ params: next })
  }
  return (
    <Panel title={t('settings.title')}>
      <LevelFields decided value={profile} onChange={p => changeProfile(p as HikerProfile)} />
      <button type="button" className="opt opt-line w-full" aria-expanded={more} onClick={() => setMore(!more)}>
        <span className="grow text-left">{t('settings.more')}</span><Icon icon={caret} size={14} className="turn" />
      </button>
      {more && <>
        <FineFields value={profile} onChange={changeProfile} />
        <Switch label={t('form.acclimatized')} checked={params.acclimatized} onChange={v => setParams({ acclimatized: v })} />
        <Pick label={t('form.alternatives')} value={params.n_alternatives} onChange={v => setParams({ n_alternatives: +v })}>
          {[0, 1, 2, 3, 4, 5].map(n => <option key={n} value={n}>{n || t('common.none')}</option>)}
        </Pick>
        <button type="button" className="btn edge" onClick={reset}>{t('form.reset')}</button>
      </>}
      <ZoneList />
    </Panel>
  )
}
