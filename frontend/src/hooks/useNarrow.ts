import { useSyncExternalStore } from 'react'

// meme seuil que screens.css : en dessous, feuille du bas au lieu de la colonne
const query = window.matchMedia('(max-width: 760px)')
const subscribe = (f: () => void) => {
  query.addEventListener('change', f)
  return () => query.removeEventListener('change', f)
}

export const useNarrow = () => useSyncExternalStore(subscribe, () => query.matches)
