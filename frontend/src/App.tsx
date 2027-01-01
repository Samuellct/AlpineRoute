import { lazy, Suspense } from 'react'
import AppProvider from './state/AppProvider'
import { useNarrow } from './hooks/useNarrow'
import { useCalculation } from './state/actions'
import { useCalc, useDisplay } from './state/context'
import { profileShown, resultShown } from './state/display'
import { t } from './i18n'
import RouteMap from './components/RouteMap'
import TripCard from './components/TripCard'
import ErrorBoundary from './components/ErrorBoundary'
import UndoBar from './components/UndoBar'

// rien de tout ca n'est utile avant le premier geste
const Result = lazy(() => import('./components/Result'))
const Settings = lazy(() => import('./components/Settings'))
const LevelDialog = lazy(() => import('./components/LevelDialog'))
const ZoneForm = lazy(() => import('./components/ZoneForm'))

// la saisie, ou la fiche ; la carte dessous, les volets dessus
function Layout() {
  const [{ result }] = useCalc()
  const [display, setDisplay] = useDisplay()
  const narrow = useNarrow()
  useCalculation()
  const shown = resultShown(display, result)
  const { panel, dialog } = display
  return (
    <div className={`app ${shown ? `has-result sheet-${display.sheet} ${profileShown(display, result) ? 'with-profile' : 'no-profile'}` : 'has-form'}`}>
      <ErrorBoundary className="absolute top-3 right-14"><RouteMap /></ErrorBoundary>
      <ErrorBoundary className="card" resetKey={result}>
        {shown ? <Suspense><Result narrow={narrow} /></Suspense> : <TripCard />}
      </ErrorBoundary>
      {narrow && panel && <button type="button" className="scrim" aria-label={t('common.close')} tabIndex={-1} onClick={() => setDisplay({ panel: null })} />}
      {panel === 'settings' && <ErrorBoundary className="panel"><Suspense><Settings /></Suspense></ErrorBoundary>}
      {dialog && <Suspense><LevelDialog key={dialog.activity} {...dialog} /></Suspense>}
      {display.drawnZone && <Suspense><ZoneForm /></Suspense>}
      <UndoBar />
    </div>
  )
}

export default function App() {
  return (
    <ErrorBoundary className="m-4">
      <AppProvider>
        <Layout />
      </AppProvider>
    </ErrorBoundary>
  )
}
