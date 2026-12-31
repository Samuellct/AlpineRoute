import { useId, useState } from 'react'
import { useApp } from '../context'
import { departureOf, profileFor, saveHikerProfile } from '../state/app'
import { fromTimeInput, toTimeInput } from '../sun'
import { useGeocode } from '../hooks/useGeocode'
import { MT_KEY } from '../maptiler'
import type { Activity, MarkerPoint } from '../types'

const MONTHS = [
  'Janvier', 'Février', 'Mars', 'Avril', 'Mai', 'Juin',
  'Juillet', 'Août', 'Septembre', 'Octobre', 'Novembre', 'Décembre',
]

// pictos profil : colores si autorise, gris barre sinon
function GlacierIcon({ on }: { on: boolean }) {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" role="img"
      aria-label={on ? 'Glacier autorisé' : 'Glacier exclu'}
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
      aria-label={on ? 'Escalade et via ferrata autorisées' : 'Escalade et via ferrata exclues'}
      className={on ? 'text-amber-300' : 'text-gray-600'} fill="none" stroke="currentColor" strokeWidth="1.5">
      <path d="M5 1v14M11 1v14M5 4h6M5 8h6M5 12h6" />
      {!on && <path d="M2 2l12 12" />}
    </svg>
  )
}

const ACTIVITIES: { id: Activity; label: string }[] = [
  { id: 'hiking', label: 'Randonnée' },
  { id: 'alpinism', label: 'Alpinisme' },
]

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
        placeholder="Rechercher un lieu..."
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
      {loading && <div className="text-[10px] text-gray-400 mt-0.5">Recherche...</div>}
    </div>
  )
}

export default function ParamsForm() {
  const { state, dispatch } = useApp()

  const reset = () => dispatch({ type: 'RESET' })

  return (
    <div className="flex flex-col gap-3 text-sm">
      {/* coords / recherche */}
      <SearchField
        label="Départ"
        point={state.startPoint}
        onSelect={pt => dispatch({ type: 'SET_START_POINT', point: pt })}
      />
      <SearchField
        label="Arrivée"
        point={state.endPoint}
        onSelect={pt => dispatch({ type: 'SET_END_POINT', point: pt })}
      />

      {/* randonnee ou alpinisme : change le profil, donc les pentes acceptees */}
      <div role="radiogroup" aria-label="Activité" className="grid grid-cols-2 rounded border border-gray-700 overflow-hidden">
        {ACTIVITIES.map(({ id, label }) => {
          const on = (state.hikerProfile?.activity ?? 'hiking') === id
          return (
            <button key={id} role="radio" aria-checked={on}
              onClick={() => {
                const profile = profileFor(id)
                if (!profile) {
                  dispatch({ type: 'OPEN_HIKER_DIALOG', activity: id, thenCalc: false })
                  return
                }
                saveHikerProfile(profile)
                dispatch({ type: 'SET_HIKER_PROFILE', profile })
              }}
              className={`py-1.5 cursor-pointer ${on ? 'bg-green-700 text-white font-medium' : 'bg-gray-800 text-gray-300 hover:bg-gray-700'}`}
            >
              {label}
            </button>
          )
        })}
      </div>

      {/* mois */}
      <div>
        <label htmlFor="month" className="text-gray-400 text-xs">Mois prévu pour la course</label>
        <select
          id="month"
          value={state.params.month}
          onChange={e => dispatch({
            type: 'SET_PARAMS', params: { month: parseInt(e.target.value) },
          })}
          className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white"
        >
          {MONTHS.map((m, i) => (
            <option key={i + 1} value={i + 1}>{m}</option>
          ))}
        </select>
      </div>

      {/* heure de depart : ne sert qu'a l'affichage, pas de nouveau calcul */}
      <div>
        <label htmlFor="departure" className="text-gray-400 text-xs">Heure de départ</label>
        <input
          id="departure"
          type="time"
          value={toTimeInput(departureOf(state))}
          onChange={e => {
            const hour = fromTimeInput(e.target.value)
            if (hour !== null) dispatch({ type: 'SET_DEPARTURE', hour })
          }}
          className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white scheme-dark"
        />
      </div>

      {/* profil marcheur */}
      <div>
        <span id="hiker-label" className="text-gray-400 text-xs">Profil du marcheur</span>
        <button aria-labelledby="hiker-label"
          onClick={() => dispatch({
            type: 'OPEN_HIKER_DIALOG', activity: state.hikerProfile?.activity ?? 'hiking', thenCalc: false,
          })}
          className="w-full flex items-center gap-2 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white hover:border-gray-500 cursor-pointer"
        >
          <span className="font-medium">{state.hikerProfile ? `T${state.hikerProfile.max_grade}` : '?'}</span>
          <GlacierIcon on={!!state.hikerProfile?.glacier} />
          <ClimbIcon on={!!state.hikerProfile?.climbing} />
        </button>
      </div>

      {/* routes alternatives */}
      <div>
        <label htmlFor="alternatives" className="text-gray-400 text-xs">Routes alternatives</label>
        <select
          id="alternatives"
          value={state.params.n_alternatives}
          onChange={e => dispatch({
            type: 'SET_PARAMS', params: { n_alternatives: parseInt(e.target.value) },
          })}
          className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white"
        >
          {[0, 1, 2, 3, 4, 5].map(n => (
            <option key={n} value={n}>{n === 0 ? 'Aucune' : n}</option>
          ))}
        </select>
      </div>

      {/* acclimatation */}
      <label className="flex items-center gap-2 cursor-pointer">
        <input
          type="checkbox"
          checked={state.params.acclimatized}
          onChange={e => dispatch({
            type: 'SET_PARAMS', params: { acclimatized: e.target.checked },
          })}
          className="accent-green-500"
        />
        <span>Acclimatation altitude</span>
      </label>

      {/* 3D toggle */}
      <label className="flex items-center gap-2 cursor-pointer">
        <input
          type="checkbox"
          checked={state.is3D}
          disabled={!MT_KEY}
          onChange={() => dispatch({ type: 'TOGGLE_3D' })}
          className="accent-green-500"
        />
        <span>{MT_KEY ? 'Relief 3D' : 'Relief 3D indisponible, clé MapTiler absente'}</span>
      </label>

      {/* reset */}
      <button
        onClick={reset}
        className="text-xs text-gray-400 hover:text-white underline cursor-pointer self-start"
      >
        Réinitialiser
      </button>
    </div>
  )
}
