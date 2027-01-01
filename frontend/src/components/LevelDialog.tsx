// avant le premier calcul d'une activite : son niveau, et ce que l'app ne sait pas
import { useState } from 'react'
import { t } from '../i18n'
import { useActions } from '../state/actions'
import { useDisplay } from '../state/context'
import { profileFor } from '../state/profile'
import type { Activity, ProfileDraft } from '../types'
import LevelFields from './LevelFields'
import Win from './Win'

export default function LevelDialog({ activity, thenCalc }: { activity: Activity; thenCalc: boolean }) {
  const [, setDisplay] = useDisplay()
  const { confirmProfile } = useActions()
  const [p, setP] = useState<ProfileDraft>(profileFor(activity) ?? { activity, max_grade: null, glacier: null, climbing: null })
  const { max_grade, glacier, climbing } = p
  const cancel = () => setDisplay({ dialog: null })
  const complete = max_grade !== null && glacier !== null && climbing !== null

  return (
    <Win title={t(`hiker.${activity}`)} onClose={cancel}>
      <div className="win-body">
        <LevelFields value={p} onChange={setP} />
        <p className="notice">{t('consent.text')}</p>
      </div>
      <div className="win-foot">
        <button type="button" className="btn" onClick={cancel}>{t('common.cancel')}</button>
        <button type="button" className="btn go" disabled={!complete}
          onClick={() => complete && confirmProfile({ activity, max_grade, glacier, climbing })}>{t(thenCalc ? 'calc.start' : 'common.confirm')}</button>
      </div>
    </Win>
  )
}
