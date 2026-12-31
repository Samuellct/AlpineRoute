// profil du marcheur, demande avant le 1er calcul de chaque activite puis modifiable
import { useState } from 'react'
import { useApp } from '../context'
import { profileFor, saveHikerProfile } from '../state/app'
import { useEscape } from '../hooks/useEscape'
import type { Activity, HikerProfile, ProfileDraft } from '../types'

// une ligne par niveau, resumee de l'echelle du Club alpin suisse (version 2023)
const GRADES = [
  { grade: 1, text: 'Chemin bien tracé' },
  { grade: 2, text: 'Sentier continu, parfois raide' },
  { grade: 3, text: 'Passages exposés, mains parfois utiles' },
  { grade: 4, text: 'Souvent sans sentier, escalade facile (I)' },
  { grade: 5, text: 'Terrain exposé, escalade facile (I-II)' },
  { grade: 6, text: 'Très exposé, escalade plus longue (II)' },
]

const TITLE_LABELS: Record<Activity, string> = {
  hiking: 'Profil de randonnée',
  alpinism: 'Profil d\'alpinisme',
}

export default function HikerProfileDialog() {
  const { state, dispatch } = useApp()
  const activity = state.hikerDialog
  if (!activity) return null
  // remonte a chaque ouverture -> repart du profil enregistre
  return <DialogBody initial={profileFor(activity) ?? { activity, max_grade: null, glacier: null, climbing: null }}
    onCancel={() => dispatch({ type: 'CLOSE_HIKER_DIALOG' })}
    onSave={p => {
      saveHikerProfile(p)
      dispatch({ type: 'SET_HIKER_PROFILE', profile: p })
    }} />
}

function YesNo({ label, value, onChange }: {
  label: string
  value: boolean | null
  onChange: (v: boolean) => void
}) {
  return (
    <div role="radiogroup" aria-label={label} className="flex items-center justify-between gap-3">
      <span>{label}</span>
      <div className="flex rounded border border-gray-700 overflow-hidden shrink-0">
        {[{ v: true, label: 'Oui' }, { v: false, label: 'Non' }].map(o => (
          <button key={o.label} role="radio" aria-checked={value === o.v} onClick={() => onChange(o.v)}
            className={`px-3 py-1 cursor-pointer ${value === o.v ? 'bg-green-700 font-medium' : 'bg-gray-800 text-gray-300 hover:bg-gray-700'}`}>
            {o.label}
          </button>
        ))}
      </div>
    </div>
  )
}

function DialogBody({ initial, onCancel, onSave }: {
  initial: ProfileDraft
  onCancel: () => void
  onSave: (p: HikerProfile) => void
}) {
  const [p, setP] = useState<ProfileDraft>(initial)
  useEscape(onCancel)
  const { max_grade, glacier, climbing } = p
  const complete = max_grade !== null && glacier !== null && climbing !== null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
      onClick={onCancel}>
      <div role="dialog" aria-modal="true" aria-labelledby="hiker-title"
        className="w-full max-w-sm max-h-full overflow-y-auto rounded-lg bg-gray-900 border border-gray-700 p-4 flex flex-col gap-3 text-sm text-white"
        onClick={e => e.stopPropagation()}>
        <h2 id="hiker-title" className="text-base font-semibold">{TITLE_LABELS[p.activity]}</h2>

        <fieldset>
          <legend className="text-gray-400 text-xs mb-1">Cotation maximale</legend>
          <div className="rounded border border-gray-700 divide-y divide-gray-700 overflow-hidden">
            {GRADES.map(({ grade, text }) => (
              <label key={grade}
                className={`flex items-center gap-2 px-2 py-1.5 cursor-pointer ${max_grade === grade ? 'bg-green-900/60' : 'bg-gray-800 hover:bg-gray-700'}`}>
                <input type="radio" name="hiker-grade" checked={max_grade === grade} className="accent-green-500"
                  onChange={() => setP(q => ({ ...q, max_grade: grade }))} />
                <span className="font-medium w-6 shrink-0">T{grade}</span>
                <span className="text-gray-300">{text}</span>
              </label>
            ))}
          </div>
        </fieldset>

        <YesNo label="Glacier" value={glacier} onChange={v => setP(q => ({ ...q, glacier: v }))} />
        <YesNo label="Escalade et via ferrata" value={climbing} onChange={v => setP(q => ({ ...q, climbing: v }))} />

        <button disabled={!complete}
          onClick={() => complete && onSave({ activity: p.activity, max_grade, glacier, climbing })}
          className={`w-full py-2 rounded font-medium ${complete
            ? 'bg-green-600 hover:bg-green-500 text-white cursor-pointer'
            : 'bg-gray-700 text-gray-500 cursor-not-allowed'}`}>
          Valider
        </button>
      </div>
    </div>
  )
}
