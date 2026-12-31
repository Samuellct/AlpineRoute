// bouton calcul + progress bar
import { useApp } from '../context'
import { tCode } from '../i18n'

export default function CalculateButton() {
  const { state, dispatch } = useApp()

  const canCalculate = state.startPoint && state.endPoint && state.calcStatus !== 'running'

  function handleClick() {
    // pas de profil -> on le demande, le calcul part a la validation
    dispatch(state.hikerProfile ? { type: 'CALC_START' } : { type: 'OPEN_HIKER_DIALOG', activity: 'hiking', thenCalc: true })
  }

  return (
    <div className="flex flex-col gap-2">
      <button
        onClick={handleClick}
        disabled={!canCalculate}
        className={`w-full py-2 rounded font-medium text-sm cursor-pointer
          ${canCalculate
            ? 'bg-green-600 hover:bg-green-500 text-white'
            : 'bg-gray-700 text-gray-500 cursor-not-allowed'
          }`}
      >
        {state.calcStatus === 'running' ? 'Calcul en cours...' : 'Calculer'}
      </button>

      {/* progress bar */}
      {state.calcStatus === 'running' && (
        <div className="flex flex-col gap-1">
          <div className="w-full h-2 bg-gray-700 rounded overflow-hidden">
            <div
              className="h-full bg-green-500 transition-all duration-300"
              style={{ width: `${state.progress}%` }}
            />
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs text-gray-400">
              {tCode('steps', state.progressStep) ?? state.progressStep}
            </span>
            <button
              onClick={() => dispatch({ type: 'CALC_CANCEL' })}
              className="shrink-0 px-3 py-1.5 text-xs bg-gray-800 hover:bg-gray-700 rounded cursor-pointer"
            >
              Annuler
            </button>
          </div>
        </div>
      )}

      {/* erreur */}
      {state.calcStatus === 'error' && state.errorMessage && (
        <div role="alert" className="text-xs text-red-300 bg-red-900/30 rounded p-2">
          {state.errorMessage}
        </div>
      )}
    </div>
  )
}
