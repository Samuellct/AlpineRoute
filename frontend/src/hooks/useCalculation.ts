// suivi du calcul demande : monte au-dessus des onglets, un seul a la fois
import { useEffect } from 'react'
import { useApp } from '../context'
import { calculateRouteAsync, cancelJob, errorText, subscribeProgress } from '../api'

export function useCalculation() {
  const { state, dispatch } = useApp()
  const { calcId, calcInput } = state
  const running = state.calcStatus === 'running'

  useEffect(() => {
    if (!running || !calcInput) return
    const abort = new AbortController()
    let unsubscribe = () => {}
    let pending: string | null = null // calcul que le serveur fait encore
    const start = async () => {
      try {
        const jobId = await calculateRouteAsync(calcInput, abort.signal)
        pending = jobId
        unsubscribe = subscribeProgress(jobId, msg => {
          if (['completed', 'error', 'cancelled'].includes(msg.status)) pending = null
          if (msg.status === 'completed' && msg.result) dispatch({ type: 'CALC_DONE', calcId, result: msg.result })
          else if (msg.status === 'error' || msg.status === 'cancelled') dispatch({ type: 'CALC_ERROR', calcId, message: msg.message })
          else dispatch({ type: 'CALC_PROGRESS', calcId, progress: msg.progress, step: msg.step })
        }, message => dispatch({ type: 'CALC_ERROR', calcId, message }))
      } catch (e) {
        if (!abort.signal.aborted) dispatch({ type: 'CALC_ERROR', calcId, message: errorText(e) })
      }
    }
    // au tour suivant : le double montage de StrictMode n'envoie pas deux calculs
    const timer = setTimeout(start, 0)
    return () => {
      clearTimeout(timer)
      abort.abort()
      unsubscribe()
      if (pending) cancelJob(pending)
    }
  }, [running, calcId, calcInput, dispatch])
}
