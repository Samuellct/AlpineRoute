import { useEffect, useRef } from 'react'

// un volet prend le focus en s'ouvrant, et le rend au bouton qui l'a ouvert
export function usePanelFocus<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  useEffect(() => {
    const before = document.activeElement as HTMLElement | null
    ref.current?.focus()
    return () => { if (before?.isConnected) before.focus() }
  }, [])
  return ref
}
