import { lazy, Suspense, type CSSProperties } from 'react'
import AppProvider from './state/AppProvider'
import { useCalculation } from './state/actions'
import { useCalc, useDisplay } from './state/context'
import { profileShown } from './state/display'
import RouteMap from './components/RouteMap'
import Sidebar from './components/Sidebar'
import ErrorBoundary from './components/ErrorBoundary'
import UndoBar from './components/UndoBar'

// recharts pese un quart du js : charge avec le premier itineraire
const ElevationProfile = lazy(() => import('./components/ElevationProfile'))
const ZoneForm = lazy(() => import('./components/ZoneForm'))

// carte et panneau s'arretent au-dessus du profil altimetrique : rien ne passe dessous
function Layout() {
  const [{ result }] = useCalc()
  const [display] = useDisplay()
  useCalculation()
  const style = { '--profile-h': profileShown(display, result) ? '12rem' : '0px' } as CSSProperties
  return (
    <div className="h-dvh w-screen relative overflow-hidden" style={style}>
      <div className="absolute inset-x-0 top-0 bottom-[var(--profile-h)]">
        <ErrorBoundary className="absolute top-3 right-14"><RouteMap /></ErrorBoundary>
        <Sidebar />
      </div>
      {result && (
        <ErrorBoundary className="absolute bottom-0 inset-x-0" resetKey={result}>
          <Suspense><ElevationProfile /></Suspense>
        </ErrorBoundary>
      )}
      <UndoBar />
      {display.drawnZone && <Suspense><ZoneForm /></Suspense>}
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
