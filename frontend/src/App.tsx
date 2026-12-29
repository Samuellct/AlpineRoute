import type { CSSProperties } from 'react'
import { AppProvider, useApp } from './context'
import { profileShown } from './types'
import { useCalculation } from './hooks/useCalculation'
import RouteMap from './components/RouteMap'
import Sidebar from './components/Sidebar'
import ElevationProfile from './components/ElevationProfile'
import ZoneForm from './components/ZoneForm'

// carte et panneau s'arretent au-dessus du profil altimetrique : rien ne passe dessous
function Layout() {
  const { state } = useApp()
  useCalculation()
  const style = { '--profile-h': profileShown(state) ? '12rem' : '0px' } as CSSProperties
  return (
    <div className="h-dvh w-screen relative overflow-hidden" style={style}>
      <div className="absolute inset-x-0 top-0 bottom-[var(--profile-h)]">
        <RouteMap />
        <Sidebar />
      </div>
      <ElevationProfile />
      <ZoneForm />
    </div>
  )
}

export default function App() {
  return (
    <AppProvider>
      <Layout />
    </AppProvider>
  )
}
