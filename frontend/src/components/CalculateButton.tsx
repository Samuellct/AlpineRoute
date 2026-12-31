// bouton calcul + progress bar
import { t, tCode } from '../i18n'
import { useActions } from '../state/actions'
import { useCalc, useRequest } from '../state/context'

export default function CalculateButton() {
  const [{ start, end }] = useRequest()
  const [calc, dispatch] = useCalc()
  const { calculate } = useActions()
  const running = calc.status === 'running'
  const canCalculate = start && end && !running

  return (
    <div className="flex flex-col gap-2">
      <button
        onClick={calculate}
        disabled={!canCalculate}
        className={`w-full py-2 rounded font-medium text-sm cursor-pointer
          ${canCalculate
            ? 'bg-accent hover:bg-accent-strong text-on-accent'
            : 'bg-control text-ink-off cursor-not-allowed'
          }`}
      >
        {running ? t('calc.running') : t('calc.start')}
      </button>

      {/* progress bar */}
      {running && (
        <div className="flex flex-col gap-1">
          <div className="w-full h-2 bg-control rounded overflow-hidden">
            <div
              className="h-full bg-accent-ink transition-all duration-300"
              style={{ width: `${calc.progress}%` }}
            />
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs text-ink-mute">
              {tCode('steps', calc.step) ?? calc.step}
            </span>
            <button
              onClick={() => dispatch({ type: 'cancel' })}
              className="shrink-0 px-3 py-1.5 text-xs bg-raised hover:bg-control rounded cursor-pointer"
            >
              {t('common.cancel')}
            </button>
          </div>
        </div>
      )}

      {/* erreur */}
      {calc.status === 'error' && (
        <div role="alert" className="text-xs text-alert-ink bg-alert-tint/60 rounded p-2">
          {calc.error}
        </div>
      )}
    </div>
  )
}
