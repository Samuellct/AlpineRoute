// etat partage : le reducteur est dans state/app.ts
import { createContext, useContext, useReducer, type ReactNode } from 'react'
import { initialState, loadHikerProfile, reducer, type Action, type AppState } from './state/app'

interface AppContextType {
  state: AppState
  dispatch: React.Dispatch<Action>
}

const AppContext = createContext<AppContextType | null>(null)

export function AppProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(reducer, null, () => ({ ...initialState, hikerProfile: loadHikerProfile() }))
  return (
    <AppContext.Provider value={{ state, dispatch }}>
      {children}
    </AppContext.Provider>
  )
}

// eslint-disable-next-line react-refresh/only-export-components
export function useApp() {
  const ctx = useContext(AppContext)
  if (!ctx) throw new Error('useApp must be inside AppProvider')
  return ctx
}
