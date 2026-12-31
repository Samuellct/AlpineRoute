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
            ? 'bg-green-600 hover:bg-green-500 text-white'
            : 'bg-gray-700 text-gray-500 cursor-not-allowed'
          }`}
      >
        {running ? t('calc.running') : t('calc.start')}
      </button>

      {/* progress bar */}
      {running && (
        <div className="flex flex-col gap-1">
          <div className="w-full h-2 bg-gray-700 rounded overflow-hidden">
            <div
              className="h-full bg-green-500 transition-all duration-300"
              style={{ width: `${calc.progress}%` }}
            />
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs text-gray-400">
              {tCode('steps', calc.step) ?? calc.step}
            </span>
            <button
              onClick={() => dispatch({ type: 'cancel' })}
              className="shrink-0 px-3 py-1.5 text-xs bg-gray-800 hover:bg-gray-700 rounded cursor-pointer"
            >
              {t('common.cancel')}
            </button>
          </div>
        </div>
      )}

      {/* erreur */}
      {calc.status === 'error' && (
        <div role="alert" className="text-xs text-red-300 bg-red-900/30 rounded p-2">
          {calc.error}
        </div>
      )}
    </div>
  )
}
