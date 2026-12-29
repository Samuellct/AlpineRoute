import { useEffect, useRef } from 'react'

// touche Echap : ferme la fenetre ouverte
export function useEscape(onEscape: () => void) {
  const fn = useRef(onEscape)
  useEffect(() => { fn.current = onEscape })
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') fn.current() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
}
