// niveau : cotation, glacier, escalade. Partage par le premier calcul et les reglages
import { climbing, glacier } from '../design/icons.json'
import { trail } from '../design/lines.gen.json'
import { t } from '../i18n'
import '../i18nMore'
import type { ProfileDraft } from '../types'
import Icon, { type IconData } from './Icon'

// une ligne par niveau, resumee de l'echelle du Club alpin suisse (version 2023)
const GRADES = [1, 2, 3, 4, 5, 6] as const

function Choice({ icon, color, label, value, onChange, decided }: {
  icon: IconData
  color: string
  label: string
  value: boolean | null
  onChange: (v: boolean) => void
  decided: boolean
}) {
  if (decided) return (
    <label className="opt"><Icon icon={icon} className={color} /><span className="grow">{label}</span>
      <input type="checkbox" role="switch" checked={!!value} onChange={e => onChange(e.target.checked)} />
    </label>
  )
  return (
    <div role="radiogroup" aria-label={label} className="opt">
      <Icon icon={icon} className={color} /><span className="grow">{label}</span>
      {[true, false].map(v => (
        <label key={String(v)} className="opt"><input type="radio" name={label} checked={value === v} onChange={() => onChange(v)} />{t(v ? 'common.yes' : 'common.no')}</label>
      ))}
    </div>
  )
}

export default function LevelFields({ value: p, onChange, decided = false }: {
  value: ProfileDraft
  onChange: (p: ProfileDraft) => void
  decided?: boolean    // deja choisi une fois : de simples interrupteurs. Sinon oui ou non, sans reponse d'office
}) {
  return (
    <>
      <fieldset className="group">
        <legend className="small">{t('hiker.maxGrade')}</legend>
        {GRADES.map(n => (
          <label key={n} className="grade">
            <input type="radio" name="grade" checked={p.max_grade === n} onChange={() => onChange({ ...p, max_grade: n })} />
            <b style={{ borderColor: trail[`T${n}`] }}>{t('hiker.grade', { n })}</b><span>{t(`hiker.grade${n}`)}</span>
          </label>
        ))}
      </fieldset>
      <Choice icon={glacier} color="text-ice" label={t('passage.glacier')} value={p.glacier} onChange={v => onChange({ ...p, glacier: v })} decided={decided} />
      <Choice icon={climbing} color="text-rock" label={t('hiker.climbing')} value={p.climbing} onChange={v => onChange({ ...p, climbing: v })} decided={decided} />
    </>
  )
}
