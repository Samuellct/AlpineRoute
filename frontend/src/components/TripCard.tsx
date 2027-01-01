// saisie : ou, comment, quand. Pendant un calcul, l'avancement prend la place des boutons
import { lazy, Suspense, useState } from 'react'
import { caret, close, gear, history, swap } from '../design/icons.json'
import { takeFocus } from '../focus'
import { t, tCode, type TextKey } from '../i18n'
import { useActions } from '../state/actions'
import { useCalc, useDisplay, useRequest } from '../state/context'
import { departureOf } from '../state/request'
import { fromTimeInput, isNear, nearDays, toTimeInput } from '../time'
import type { Activity, RouteParams } from '../types'
import ErrorBoundary from './ErrorBoundary'
import Icon from './Icon'
import PlaceField from './PlaceField'
import Seg from './Seg'

const HistoryList = lazy(() => import('./HistoryList'))

const MONTHS = Array.from({ length: 12 }, (_, i) => i + 1)
const ACTIVITIES: Activity[] = ['hiking', 'alpinism']

function Progress() {
  const [calc, dispatch] = useCalc()
  return (
    <div className="pad">
      <div className="row">
        <span className="grow" role="status">{tCode('steps', calc.step) ?? t('calc.running')}</span>
        <button type="button" className="btn" onClick={() => dispatch({ type: 'cancel' })}>{t('common.cancel')}</button>
      </div>
      <div className="bar" role="progressbar" aria-label={t('calc.running')} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(calc.progress)}>
        <i style={{ width: `${calc.progress}%` }} />
      </div>
    </div>
  )
}

export default function TripCard() {
  const [request, setRequest] = useRequest()
  const [calc] = useCalc()
  const [display, setDisplay] = useDisplay()
  const { calculate, chooseActivity, openSettings } = useActions()
  const [searching, setSearching] = useState(false)
  const [past, setPast] = useState(false)
  const { start, end, params } = request
  const running = calc.status === 'running'
  const near = nearDays(params.month)
  const setParams = (p: Partial<RouteParams>) => setRequest({ params: { ...params, ...p } })

  return (
    <section className="card surface" aria-label={t('trip.title')}>
      <div className="ends">
        <div className="grow">
          <PlaceField kind="start" point={start} onSelect={p => setRequest({ start: p })} onSearch={setSearching} onMap={() => setDisplay({ placing: 'start', drawing: false })} />
          <PlaceField kind="end" point={end} onSelect={p => setRequest({ end: p })} onSearch={setSearching} onMap={() => setDisplay({ placing: 'end', drawing: false })} />
        </div>
        {!searching && (
          <div>
            {calc.result && <button ref={takeFocus} type="button" className="icon-btn" aria-label={t('trip.back')} onClick={() => setDisplay({ editing: null })}><Icon icon={close} size={17} /></button>}
            <button type="button" className="icon-btn" aria-label={t('trip.swap')} onClick={() => setRequest({ start: end, end: start })}><Icon icon={swap} size={16} /></button>
          </div>
        )}
      </div>
      {!searching && <>
        <div className="pad">
          <Seg label={t('form.activity')} value={request.activity} onChange={chooseActivity} options={ACTIVITIES.map(id => ({ id, text: t(`activity.${id}`) }))} />
          <div className="two">
            <label className="ask"><span>{t('form.month')}</span>
              <select value={params.month} onChange={e => setParams({ month: +e.target.value, date: undefined })}>
                {MONTHS.map(m => <option key={m} value={m}>{t(`months.${m}` as TextKey)}</option>)}
              </select>
            </label>
            {/* l'heure ne sert qu'a l'affichage, pas de nouveau calcul */}
            <label className="ask"><span>{t('form.departure')}</span>
              <input type="time" value={toTimeInput(departureOf(request))}
                onChange={e => { const hour = fromTimeInput(e.target.value); if (hour !== null) setRequest({ departureHour: hour }) }} />
            </label>
            <label className="ask"><span>{t('form.snow')}</span>
              <select value={params.conditions ?? ''} onChange={e => setParams({ conditions: (e.target.value || undefined) as RouteParams['conditions'] })}>
                <option value="">{t('form.snowUnknown')}</option><option value="dry">{t('form.snowDry')}</option><option value="snowy">{t('form.snowPatches')}</option>
              </select>
            </label>
            {near && (
              <label className="ask"><span>{t('form.day')}</span>
                <input type="date" min={near.min} max={near.max} value={params.date ?? ''} aria-describedby="day-note"
                  onChange={e => setParams({ date: isNear(e.target.value, params.month) ? e.target.value : undefined })} />
              </label>
            )}
          </div>
          {near && <p id="day-note" className="small">{t('form.dayNote')}</p>}
          {calc.status === 'error' && <div role="alert" className="error">{calc.error}</div>}
        </div>
        {running ? <Progress /> : (
          <div className="card-foot row">
            <button type="button" className="btn" aria-expanded={display.panel === 'settings'} onClick={openSettings}><Icon icon={gear} />{t('settings.title')}</button>
            <span className="grow" />
            <button type="button" className="btn go" disabled={!start || !end} onClick={calculate}>{t(calc.status === 'error' ? 'calc.retry' : 'calc.start')}</button>
          </div>
        )}
        <div className="block opt-line">
          <button type="button" className="line" aria-expanded={past} onClick={() => setPast(!past)}>
            <span className="pi"><Icon icon={history} /></span><span className="grow">{t('history.title')}</span><Icon icon={caret} size={14} className="turn" />
          </button>
          {past && <ErrorBoundary><Suspense><HistoryList /></Suspense></ErrorBoundary>}
        </div>
      </>}
    </section>
  )
}
