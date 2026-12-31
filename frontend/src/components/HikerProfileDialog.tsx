// profil du marcheur, demande avant le 1er calcul de chaque activite puis modifiable
import { useState } from 'react'
import { t } from '../i18n'
import { useActions } from '../state/actions'
import { useDisplay } from '../state/context'
import { profileFor } from '../state/profile'
import { useEscape } from '../hooks/useEscape'
import type { Activity, HikerProfile, ProfileDraft } from '../types'

// une ligne par niveau, resumee de l'echelle du Club alpin suisse (version 2023)
const GRADES = [1, 2, 3, 4, 5, 6] as const

export default function HikerProfileDialog({ activity }: { activity: Activity }) {
  const [, setDisplay] = useDisplay()
  const { confirmProfile } = useActions()
  // monte a chaque ouverture -> repart du profil enregistre
  return <DialogBody initial={profileFor(activity) ?? { activity, max_grade: null, glacier: null, climbing: null }}
    onCancel={() => setDisplay({ dialog: null })} onSave={confirmProfile} />
}

function YesNo({ label, value, onChange }: {
  label: string
  value: boolean | null
  onChange: (v: boolean) => void
}) {
  return (
    <div role="radiogroup" aria-label={label} className="flex items-center justify-between gap-3">
      <span>{label}</span>
      <div className="flex rounded border border-line overflow-hidden shrink-0">
        {[{ v: true, label: t('common.yes') }, { v: false, label: t('common.no') }].map(o => (
          <button key={o.label} role="radio" aria-checked={value === o.v} onClick={() => onChange(o.v)}
            className={`px-3 py-1 cursor-pointer ${value === o.v ? 'bg-accent text-on-accent font-medium' : 'bg-raised text-ink-soft hover:bg-control'}`}>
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
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-scrim/60 p-4"
      onClick={onCancel}>
      <div role="dialog" aria-modal="true" aria-labelledby="hiker-title"
        className="w-full max-w-sm max-h-full overflow-y-auto rounded-lg bg-panel border border-line p-4 flex flex-col gap-3 text-sm text-ink"
        onClick={e => e.stopPropagation()}>
        <h2 id="hiker-title" className="text-base font-semibold">{t(`hiker.${p.activity}`)}</h2>

        <fieldset>
          <legend className="text-ink-mute text-xs mb-1">{t('hiker.maxGrade')}</legend>
          <div className="rounded border border-line divide-y divide-line overflow-hidden">
            {GRADES.map(grade => (
              <label key={grade}
                className={`flex items-center gap-2 px-2 py-1.5 cursor-pointer ${max_grade === grade ? 'bg-accent-tint/60' : 'bg-raised hover:bg-control'}`}>
                <input type="radio" name="hiker-grade" checked={max_grade === grade} className="accent-accent"
                  onChange={() => setP(q => ({ ...q, max_grade: grade }))} />
                <span className="font-medium w-6 shrink-0">{t('hiker.grade', { n: grade })}</span>
                <span className="text-ink-soft">{t(`hiker.grade${grade}`)}</span>
              </label>
            ))}
          </div>
        </fieldset>

        <YesNo label={t('results.glacier')} value={glacier} onChange={v => setP(q => ({ ...q, glacier: v }))} />
        <YesNo label={t('hiker.climbing')} value={climbing} onChange={v => setP(q => ({ ...q, climbing: v }))} />

        <button disabled={!complete}
          onClick={() => complete && onSave({ activity: p.activity, max_grade, glacier, climbing })}
          className={`w-full py-2 rounded font-medium ${complete
            ? 'bg-accent hover:bg-accent-strong text-on-accent cursor-pointer'
            : 'bg-control text-ink-off cursor-not-allowed'}`}>
          {t('common.confirm')}
        </button>
      </div>
    </div>
  )
}
