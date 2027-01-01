// recherche de lieu a la validation (Entree), plus d'autocompletion
import { useState, useRef, useCallback } from 'react'
import { searchPlace } from '../api'
import type { PlaceResult } from '../types'

const MIN_GAP_MS = 1000

export function useGeocode() {
  const [results, setResults] = useState<PlaceResult[]>([])
  const [loading, setLoading] = useState(false)
  const [asked, setAsked] = useState(false)   // une reponse est arrivee, meme vide
  const lastRef = useRef({ q: '', at: 0 })

  const search = useCallback(async (query: string) => {
    const q = query.trim()
    if (q.length < 3) return
    const now = Date.now()
    // meme requete ou Entree martele : on ne relance pas
    if (q === lastRef.current.q || now - lastRef.current.at < MIN_GAP_MS) return
    lastRef.current = { q, at: now }

    setLoading(true)
    let found: PlaceResult[] = []
    try {
      found = await searchPlace(q)
    } catch {
      // rien trouve ou serveur muet : la liste le dit pareil
    }
    setLoading(false)
    if (lastRef.current.q !== q) return // on a retape entre-temps
    setResults(found)
    setAsked(true)
  }, [])

  const clear = useCallback(() => {
    setResults([])
    setAsked(false)
    lastRef.current = { q: '', at: 0 }
  }, [])

  return { results, loading, asked, search, clear }
}
