// profil du marcheur, demande avant le 1er calcul puis modifiable
import { useState } from 'react'
import { useApp, saveHikerProfile } from '../context'
import { DEFAULT_HIKER_PROFILE } from '../types'
import type { HikerProfile } from '../types'

const GRADES = [1, 2, 3, 4, 5, 6]

export default function HikerProfileDialog() {
  const { state, dispatch } = useApp()
  if (!state.hikerDialogOpen) return null
  // remonte a chaque ouverture -> repart du profil enregistre
  return <DialogBody initial={state.hikerProfile ?? DEFAULT_HIKER_PROFILE}
    onCancel={() => dispatch({ type: 'CLOSE_HIKER_DIALOG' })}
    onSave={p => {
      saveHikerProfile(p)
      dispatch({ type: 'SET_HIKER_PROFILE', profile: p })
    }} />
}

function DialogBody({ initial, onCancel, onSave }: {
  initial: HikerProfile
  onCancel: () => void
  onSave: (p: HikerProfile) => void
}) {
  const [p, setP] = useState<HikerProfile>(initial)

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
      onClick={onCancel}>
      <div role="dialog" aria-modal="true" aria-labelledby="hiker-title"
        className="w-full max-w-xs rounded-lg bg-gray-900 border border-gray-700 p-4 flex flex-col gap-3 text-sm text-white"
        onClick={e => e.stopPropagation()}>
        <h2 id="hiker-title" className="text-base font-semibold">Profil</h2>

        <div>
          <label htmlFor="hiker-grade" className="text-gray-400 text-xs">Cotation maximale</label>
          <select id="hiker-grade" value={p.max_grade}
            onChange={e => setP({ ...p, max_grade: parseInt(e.target.value) })}
            className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-white">
            {GRADES.map(g => <option key={g} value={g}>T{g}</option>)}
          </select>
        </div>

        <label className="flex items-center gap-2 cursor-pointer">
          <input type="checkbox" checked={p.glacier} className="accent-green-500"
            onChange={e => setP({ ...p, glacier: e.target.checked })} />
          <span>Glacier</span>
        </label>

        <label className="flex items-center gap-2 cursor-pointer">
          <input type="checkbox" checked={p.climbing} className="accent-green-500"
            onChange={e => setP({ ...p, climbing: e.target.checked })} />
          <span>Escalade et via ferrata</span>
        </label>

        <button onClick={() => onSave(p)}
          className="w-full py-2 rounded font-medium bg-green-600 hover:bg-green-500 text-white cursor-pointer">
          Valider
        </button>
      </div>
    </div>
  )
}
