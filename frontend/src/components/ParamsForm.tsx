import { useId, useState } from 'react'
import { t, type TextKey } from '../i18n'
import { useActions } from '../state/actions'
import { useDisplay, useRequest } from '../state/context'
import { departureOf } from '../state/request'
import { fromTimeInput, toTimeInput } from '../sun'
import { useGeocode } from '../hooks/useGeocode'
import { useMapFiles } from '../state/queries'
import type { Activity, MarkerPoint } from '../types'

const MONTHS = Array.from({ length: 12 }, (_, i) => i + 1)

// pictos profil : colores si autorise, gris barre sinon
function GlacierIcon({ on }: { on: boolean }) {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" role="img"
      aria-label={t(on ? 'hiker.glacierOn' : 'hiker.glacierOff')}
      className={on ? 'text-sky-300' : 'text-gray-600'} fill="none" stroke="currentColor" strokeWidth="1.5">
      <path d="M1 14L6 5l3 4 2-3 4 8z" />
      <path d="M4.5 8l1.5-3 1.6 2.1" fill="currentColor" />
      {!on && <path d="M2 2l12 12" />}
    </svg>
  )
}

function ClimbIcon({ on }: { on: boolean }) {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" role="img"
      aria-label={t(on ? 'hiker.climbingOn' : 'hiker.climbingOff')}
      className={on ? 'text-amber-300' : 'text-gray-600'} fill="none" stroke="currentColor" strokeWidth="1.5">
      <path d="M5 1v14M11 1v14M5 4h6M5 8h6M5 12h6" />
      {!on && <path d="M2 2l12 12" />}
    </svg>
  )
}

const ACTIVITIES: Activity[] = ['hiking', 'alpinism']

// champ de recherche de lieu (requete a Entree) + affichage coords
function SearchField({ label, point, onSelect }: {
  label: string
  point: MarkerPoint | null
  onSelect: (pt: MarkerPoint) => void
}) {
  const [query, setQuery] = useState('')
  const [open, setOpen] = useState(false)
  const { results, loading, search, clear } = useGeocode()
  const id = useId()

  // coords formatees si point defini par clic carte
  const displayValue = point && !open
    ? `${point.lat.toFixed(5)}, ${point.lng.toFixed(5)}`
    : query

  return (
    <div className="relative">
      <label htmlFor={id} className="text-gray-400 text-xs">{label}</label>
      <input
        id={id}
        value={displayValue}
        onChange={e => { setQuery(e.target.value); setOpen(true); clear() }}
        onKeyDown={e => {
          if (e.key === 'Enter') { e.preventDefault(); setOpen(true); search(query) }
          if (e.key === 'Escape') setOpen(false)
        }}
        onFocus={() => { if (!point) setOpen(true) }}
        onBlur={() => setTimeout(() => setOpen(false), 200)}
        placeholder={t('form.search')}
        className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white text-sm"
      />
      {open && results.length > 0 && (
        <div className="absolute z-30 w-full bg-gray-800 border border-gray-700 rounded mt-1 max-h-48 overflow-y-auto shadow-lg">
          {results.map((r, i) => (
            <div key={i}
              onMouseDown={() => {
                onSelect({ lat: parseFloat(r.lat), lng: parseFloat(r.lon) })
                setQuery(r.display_name.split(',')[0])
                setOpen(false)
              }}
              className="px-2 py-1.5 text-sm text-white hover:bg-gray-700 cursor-pointer truncate"
            >
              {r.display_name}
            </div>
          ))}
        </div>
      )}
      {loading && <div className="text-[10px] text-gray-400 mt-0.5">{t('form.searching')}</div>}
    </div>
  )
}

export default function ParamsForm() {
  const [request, setRequest] = useRequest()
  const [{ is3D }, setDisplay] = useDisplay()
  const { chooseActivity, reset } = useActions()
  const { params, profile } = request
  const relief = useMapFiles()?.relief
  const setParams = (p: Partial<typeof params>) => setRequest({ params: { ...params, ...p } })

  return (
    <div className="flex flex-col gap-3 text-sm">
      {/* coords / recherche */}
      <SearchField
        label={t('form.start')}
        point={request.start}
        onSelect={start => setRequest({ start })}
      />
      <SearchField
        label={t('form.end')}
        point={request.end}
        onSelect={end => setRequest({ end })}
      />

      {/* randonnee ou alpinisme : change le profil, donc les pentes acceptees */}
      <div role="radiogroup" aria-label={t('form.activity')} className="grid grid-cols-2 rounded border border-gray-700 overflow-hidden">
        {ACTIVITIES.map(id => {
          const on = request.activity === id
          return (
            <button key={id} role="radio" aria-checked={on}
              onClick={() => chooseActivity(id)}
              className={`py-1.5 cursor-pointer ${on ? 'bg-green-700 text-white font-medium' : 'bg-gray-800 text-gray-300 hover:bg-gray-700'}`}
            >
              {t(`activity.${id}`)}
            </button>
          )
        })}
      </div>

      {/* mois */}
      <div>
        <label htmlFor="month" className="text-gray-400 text-xs">{t('form.month')}</label>
        <select
          id="month"
          value={params.month}
          onChange={e => setParams({ month: parseInt(e.target.value) })}
          className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white"
        >
          {MONTHS.map(m => (
            <option key={m} value={m}>{t(`months.${m}` as TextKey)}</option>
          ))}
        </select>
      </div>

      {/* heure de depart : ne sert qu'a l'affichage, pas de nouveau calcul */}
      <div>
        <label htmlFor="departure" className="text-gray-400 text-xs">{t('form.departure')}</label>
        <input
          id="departure"
          type="time"
          value={toTimeInput(departureOf(request))}
          onChange={e => {
            const hour = fromTimeInput(e.target.value)
            if (hour !== null) setRequest({ departureHour: hour })
          }}
          className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white scheme-dark"
        />
      </div>

      {/* profil marcheur */}
      <div>
        <span id="hiker-label" className="text-gray-400 text-xs">{t('form.profile')}</span>
        <button aria-labelledby="hiker-label"
          onClick={() => setDisplay({ dialog: { activity: request.activity, thenCalc: false } })}
          className="w-full flex items-center gap-2 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white hover:border-gray-500 cursor-pointer"
        >
          <span className="font-medium">{profile ? t('hiker.grade', { n: profile.max_grade }) : '?'}</span>
          <GlacierIcon on={!!profile?.glacier} />
          <ClimbIcon on={!!profile?.climbing} />
        </button>
      </div>

      {/* routes alternatives */}
      <div>
        <label htmlFor="alternatives" className="text-gray-400 text-xs">{t('form.alternatives')}</label>
        <select
          id="alternatives"
          value={params.n_alternatives}
          onChange={e => setParams({ n_alternatives: parseInt(e.target.value) })}
          className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white"
        >
          {[0, 1, 2, 3, 4, 5].map(n => (
            <option key={n} value={n}>{n === 0 ? t('common.none') : n}</option>
          ))}
        </select>
      </div>

      {/* acclimatation */}
      <label className="flex items-center gap-2 cursor-pointer">
        <input
          type="checkbox"
          checked={params.acclimatized}
          onChange={e => setParams({ acclimatized: e.target.checked })}
          className="accent-green-500"
        />
        <span>{t('form.acclimatized')}</span>
      </label>

      {/* 3D toggle */}
      <label className="flex items-center gap-2 cursor-pointer">
        <input
          type="checkbox"
          checked={is3D}
          disabled={!relief}
          onChange={() => setDisplay({ is3D: !is3D })}
          className="accent-green-500"
        />
        <span>{t('form.relief')}</span>
      </label>

      {/* reset */}
      <button
        onClick={reset}
        className="text-xs text-gray-400 hover:text-white underline cursor-pointer self-start"
      >
        {t('form.reset')}
      </button>
    </div>
  )
}
