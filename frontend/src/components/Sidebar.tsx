// sidebar retractable -- onglets calcul / historique
import { lazy, Suspense } from 'react'
import { t } from '../i18n'
import { useCalc, useDisplay } from '../state/context'
import ParamsForm from './ParamsForm'
import CalculateButton from './CalculateButton'
import ZonePanel from './ZonePanel'
import ErrorBoundary from './ErrorBoundary'

// rien de tout ca n'est utile avant le premier geste
const RouteStats = lazy(() => import('./RouteStats'))
const ExportButtons = lazy(() => import('./ExportButtons'))
const HistoryPanel = lazy(() => import('./HistoryPanel'))
const HikerProfileDialog = lazy(() => import('./HikerProfileDialog'))

export default function Sidebar() {
  const [{ result }] = useCalc()
  const [{ sidebarOpen, tab, dialog }, setDisplay] = useDisplay()

  return (
    <>
      {dialog && <Suspense><HikerProfileDialog key={dialog.activity} activity={dialog.activity} /></Suspense>}

      {/* toggle button -- toujours visible */}
      <button
        onClick={() => setDisplay({ sidebarOpen: !sidebarOpen })}
        className={`absolute top-3 z-20 bg-gray-900/90 text-white
          ${sidebarOpen ? 'left-[272px] sm:left-[330px]' : 'left-3'} w-9 h-9 rounded flex items-center justify-center
          hover:bg-gray-700 cursor-pointer text-lg shadow`}
        aria-label={t(sidebarOpen ? 'panel.hide' : 'panel.show')}
      >
        {sidebarOpen ? '\u2039' : '\u203A'}
      </button>

      {/* panneau */}
      <div
        className={`absolute top-0 left-0 h-full w-80 z-10
          bg-gray-900/95 backdrop-blur-sm text-white
          transition-transform duration-300 overflow-y-auto
          ${sidebarOpen ? 'translate-x-0' : '-translate-x-full'}`}
      >
        <div className="p-4 flex flex-col gap-4">
          <h1 className="text-lg font-bold tracking-tight">AlpineRoute</h1>

          {/* tabs */}
          <div className="flex border-b border-gray-700">
            <button
              onClick={() => setDisplay({ tab: 'calcul' })}
              className={`flex-1 py-1.5 text-xs font-medium cursor-pointer
                ${tab === 'calcul'
                  ? 'text-white border-b-2 border-green-500'
                  : 'text-gray-400 hover:text-gray-300'
                }`}
            >
              {t('panel.calc')}
            </button>
            <button
              onClick={() => setDisplay({ tab: 'historique' })}
              className={`flex-1 py-1.5 text-xs font-medium cursor-pointer
                ${tab === 'historique'
                  ? 'text-white border-b-2 border-green-500'
                  : 'text-gray-400 hover:text-gray-300'
                }`}
            >
              {t('panel.history')}
            </button>
          </div>

          {/* contenu tab */}
          {tab === 'calcul' ? (
            <>
              <ParamsForm />
              <CalculateButton />
              {result && (
                <ErrorBoundary resetKey={result}>
                  <Suspense>
                    <RouteStats />
                    <ExportButtons />
                  </Suspense>
                </ErrorBoundary>
              )}
              <ZonePanel />
            </>
          ) : (
            <ErrorBoundary><Suspense><HistoryPanel /></Suspense></ErrorBoundary>
          )}
        </div>
      </div>
    </>
  )
}
