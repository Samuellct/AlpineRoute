import { lazy, Suspense, type CSSProperties } from 'react'
import { AppProvider, useApp } from './context'
import { profileShown } from './types'
import { useCalculation } from './hooks/useCalculation'
import RouteMap from './components/RouteMap'
import Sidebar from './components/Sidebar'
import ErrorBoundary from './components/ErrorBoundary'
import ZoneForm from './components/ZoneForm'

// recharts pese un quart du js : charge avec le premier itineraire
const ElevationProfile = lazy(() => import('./components/ElevationProfile'))

// carte et panneau s'arretent au-dessus du profil altimetrique : rien ne passe dessous
function Layout() {
  const { state } = useApp()
  useCalculation()
  const style = { '--profile-h': profileShown(state) ? '12rem' : '0px' } as CSSProperties
  return (
    <div className="h-dvh w-screen relative overflow-hidden" style={style}>
      <div className="absolute inset-x-0 top-0 bottom-[var(--profile-h)]">
        <ErrorBoundary className="absolute top-3 right-14"><RouteMap /></ErrorBoundary>
        <Sidebar />
      </div>
      {state.routeResult && (
        <ErrorBoundary className="absolute bottom-0 inset-x-0" resetKey={state.routeResult}>
          <Suspense><ElevationProfile /></Suspense>
        </ErrorBoundary>
      )}
      <ZoneForm />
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
