// reglages fins : pente et ressauts, demandes aussi avec le niveau en alpinisme, puis le reste
import { t } from '../i18n'
import '../i18nMore'
import { SLOPES } from '../state/profile'
import type { HikerProfile, ProfileDraft } from '../types'

const STEPS = [0, 10, 20, 30, 45, 60]
const PACES = [['slow', 0.8], ['normal', 1], ['fast', 1.25]] as const

export function Pick({ label, value, onChange, children }: { label: string; value: number | string; onChange: (v: string) => void; children: React.ReactNode }) {
  return (
    <label className="opt ask-line"><span className="grow">{label}</span>
      <select value={value} onChange={e => onChange(e.target.value)}>{children}</select>
    </label>
  )
}

export function Switch({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="opt"><span className="grow">{label}</span>
      <input type="checkbox" role="switch" checked={checked} onChange={e => onChange(e.target.checked)} />
    </label>
  )
}

export function SteepFields<P extends ProfileDraft>({ value: p, onChange }: { value: P; onChange: (p: P) => void }) {
  const alpine = p.activity === 'alpinism'
  return <>
    <Pick label={t('fine.slope')} value={p.max_slope_deg ?? ''} onChange={v => onChange({ ...p, max_slope_deg: v ? +v : undefined })}>
      {!alpine && <option value="">{t('fine.byGrade')}</option>}
      {SLOPES[p.activity].map(n => <option key={n} value={n}>{n}°</option>)}
    </Pick>
    {(alpine || p.climbing) && (
      <Pick label={t('fine.step')} value={p.max_step_m ?? 60} onChange={v => onChange({ ...p, max_step_m: +v })}>
        {STEPS.map(n => <option key={n} value={n}>{n ? `${n} m` : t('fine.noStep')}</option>)}
      </Pick>
    )}
  </>
}

export default function FineFields({ value: p, onChange }: { value: HikerProfile; onChange: (p: HikerProfile) => void }) {
  return <>
    <SteepFields value={p} onChange={onChange} />
    <Switch label={t('fine.stay')} checked={!!p.stay_on_trails} onChange={v => onChange({ ...p, stay_on_trails: v })} />
    {p.activity === 'alpinism' && p.glacier && (
      <Switch label={t('fine.avoidGlacier')} checked={p.avoid_glacier !== false} onChange={v => onChange({ ...p, avoid_glacier: v })} />
    )}
    <Pick label={t('fine.pace')} value={p.pace ?? 1} onChange={v => onChange({ ...p, pace: +v })}>
      {PACES.map(([id, n]) => <option key={id} value={n}>{t(`fine.${id}`)}</option>)}
    </Pick>
  </>
}
