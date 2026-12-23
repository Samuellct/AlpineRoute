// recherche de lieu a la validation (Entree), plus d'autocompletion
import { useState, useRef, useCallback } from 'react'
import { searchPlace } from '../api'
import type { PlaceResult } from '../types'

const MIN_GAP_MS = 1000

export function useGeocode() {
  const [results, setResults] = useState<PlaceResult[]>([])
  const [loading, setLoading] = useState(false)
  const lastRef = useRef({ q: '', at: 0 })

  const search = useCallback(async (query: string) => {
    const q = query.trim()
    if (q.length < 3) return
    const now = Date.now()
    // meme requete ou Entree martele : on ne relance pas
    if (q === lastRef.current.q || now - lastRef.current.at < MIN_GAP_MS) return
    lastRef.current = { q, at: now }

    setLoading(true)
    try {
      setResults(await searchPlace(q))
    } catch {
      setResults([])
    } finally {
      setLoading(false)
    }
  }, [])

  const clear = useCallback(() => {
    setResults([])
    lastRef.current = { q: '', at: 0 }
  }, [])

  return { results, loading, search, clear }
}
